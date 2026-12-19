"""Causal Asymmetric CTA / Trend-Momentum Replication Kernel (`QS-V03-03`, VETO #9)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import infer_bar_interval_sec
from rea_quant.reverse.kernels import (
    CTA_ENTRY_PRIMITIVES,
    CTA_EXIT_PRIMITIVES,
    _validate_float_param,
    _validate_int_param,
    build_daily_mtm_dataframe,
    build_kernel_symbol_features,
    compute_causal_bar_qv_24h_lag,
    compute_causal_cash_regime_map,
    compute_cta_exit_signals,
    compute_cta_primitive_signals,
    eval_filter_mask,
    prepare_kernel_causal_context,
    resolve_causal_bar_universe,
    summarize_kernel_result,
    utc_day_str,
    validate_entry_filters,
)


def run_asymmetric_cta_kernel(
    market_ohlcv: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
    funding_map: dict[str, pd.DataFrame] | None = None,
    mtf_map: dict[str, dict[str, pd.DataFrame]] | None = None,
    initial_equity: float = 10_000.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    since_ms: int | None = None,
    until_ms: int | None = None,
    universe_top_n: int | None = None,
    min_listing_age_days: float | None = None,
    benchmark_daily_rets: pd.Series | None = None,
    rf_annual_pct: float = 4.0,
    warmup_end_ts_ms: int | None = None,
) -> dict[str, Any]:
    """Run strictly causal Asymmetric CTA kernel with entry-bar stop-first, gap handling, convex trail & pyramiding."""
    cfg = dict(params or {})
    entry_filters = validate_entry_filters(cfg.get("entry_filters"))
    directions = [str(d).upper() for d in (cfg.get("directions") or ["LONG", "SHORT"])]
    directions = [d for d in directions if d in ("LONG", "SHORT")] or ["LONG", "SHORT"]

    entry_primitive = str(cfg.get("entry_primitive", "donchian_breakout")).strip().lower()
    if entry_primitive not in CTA_ENTRY_PRIMITIVES:
        raise ValueError(
            f"Unsupported asymmetric_cta entry_primitive: {entry_primitive!r} (allowed: {CTA_ENTRY_PRIMITIVES})"
        )
    entry_lookback = max(2, int(cfg.get("entry_lookback", cfg.get("donchian_bars", 20))))
    atr_period = max(2, int(cfg.get("atr_period", 14)))
    pullback_atr = float(cfg.get("pullback_atr", 0.75))
    z_entry = float(cfg.get("z_entry", 1.5))
    raw_fast_span = cfg.get("fast_ema_span", 9)
    raw_slow_span = cfg.get("slow_ema_span", 21)
    if isinstance(raw_fast_span, bool) or isinstance(raw_slow_span, bool):
        raise ValueError("fast_ema_span and slow_ema_span must be integers")
    fast_ema_span = int(raw_fast_span)
    slow_ema_span = int(raw_slow_span)
    if not (2 <= fast_ema_span < slow_ema_span):
        raise ValueError(
            f"ema_cross requires 2 <= fast_ema_span < slow_ema_span, got fast_ema_span={raw_fast_span!r}, slow_ema_span={raw_slow_span!r}"
        )
    # Optional v0.6 RSI / Bollinger / TSMOM entry & causal exit parameters (validated upfront)
    rsi_period = _validate_int_param(
        cfg.get("rsi_period", 2 if entry_primitive == "rsi_reversion" else 14), "rsi_period", 2
    )
    rsi_long_threshold = (
        _validate_float_param(cfg["rsi_long_threshold"], "rsi_long_threshold", 0.0, 100.0)
        if cfg.get("rsi_long_threshold") is not None
        else None
    )
    rsi_short_threshold = (
        _validate_float_param(cfg["rsi_short_threshold"], "rsi_short_threshold", 0.0, 100.0)
        if cfg.get("rsi_short_threshold") is not None
        else None
    )
    rsi_signal_span = _validate_int_param(cfg.get("rsi_signal_span", 0), "rsi_signal_span", 0)
    if rsi_signal_span == 1:
        raise ValueError("rsi_signal_span must be 0 (threshold mode) or >= 2 (RSI-EMA crossover mode)")
    rsi_mid = _validate_float_param(cfg.get("rsi_mid", 50.0), "rsi_mid", 0.0, 100.0)
    bb_period = _validate_int_param(cfg.get("bb_period", 20), "bb_period", 2)
    bb_std = _validate_float_param(cfg.get("bb_std", 2.0), "bb_std", 1e-6)
    bb_ddof = _validate_int_param(cfg.get("bb_ddof", 0), "bb_ddof", 0)
    if bb_ddof not in (0, 1):
        raise ValueError(f"bb_ddof must be 0 or 1, got {bb_ddof!r}")
    bb_cross_back = bool(cfg.get("bb_cross_back", False))
    trend_ma_period = _validate_int_param(cfg.get("trend_ma_period", 0), "trend_ma_period", 0)
    trend_ma_type = str(cfg.get("trend_ma_type", "sma")).strip().lower()
    if trend_ma_type not in ("sma", "ema"):
        raise ValueError(f"trend_ma_type must be 'sma' or 'ema', got {trend_ma_type!r}")
    tsmom_lookback = (
        _validate_int_param(cfg["tsmom_lookback"], "tsmom_lookback", 2)
        if cfg.get("tsmom_lookback") is not None
        else None
    )
    rebalance_every_bars = _validate_int_param(cfg.get("rebalance_every_bars", 1), "rebalance_every_bars", 1)

    exit_primitive = str(cfg.get("exit_primitive", "none") or "none").strip().lower()
    if exit_primitive not in CTA_EXIT_PRIMITIVES:
        raise ValueError(
            f"Unsupported asymmetric_cta exit_primitive: {exit_primitive!r} (allowed: {CTA_EXIT_PRIMITIVES})"
        )
    exit_ma_period = _validate_int_param(
        cfg.get("exit_ma_period", bb_period if entry_primitive.startswith("bollinger") else 20),
        "exit_ma_period",
        2,
    )
    exit_ma_type = str(cfg.get("exit_ma_type", "sma")).strip().lower()
    exit_ma_mode = str(cfg.get("exit_ma_mode", "trend")).strip().lower()
    exit_fast_span = _validate_int_param(cfg.get("exit_fast_span", 20), "exit_fast_span", 2)
    exit_slow_span = _validate_int_param(cfg.get("exit_slow_span", 50), "exit_slow_span", 3)
    exit_lookback = _validate_int_param(cfg.get("exit_lookback", 10), "exit_lookback", 2)

    cash_regime_rule = cfg.get("cash_regime_rule") or cfg.get("regime_filter")
    raw_init_sl_atr = cfg.get("init_sl_atr", 2.0) if "init_sl_atr" in cfg else 2.0
    init_sl_atr: float | None = float(raw_init_sl_atr) if raw_init_sl_atr is not None else None
    init_sl_pct = float(cfg["init_sl_pct"]) if cfg.get("init_sl_pct") is not None else None
    if init_sl_atr is None and (init_sl_pct is None or init_sl_pct <= 0):
        init_sl_atr = 2.0
    raw_tp = cfg.get("fixed_tp_pct")
    if raw_tp is None:
        raw_tp = cfg.get("take_profit_pct")
    fixed_tp_pct: float | None = None
    if raw_tp is not None:
        if isinstance(raw_tp, bool):
            raise ValueError(f"fixed_tp_pct must be a positive finite number, got {raw_tp!r}")
        try:
            tp_val = float(raw_tp)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"fixed_tp_pct must be a positive finite number, got {raw_tp!r}") from exc
        if not (math.isfinite(tp_val) and tp_val > 0.0):
            raise ValueError(f"fixed_tp_pct must be finite and > 0.0, got {raw_tp!r}")
        fixed_tp_pct = tp_val
    raw_atr_tp = cfg.get("atr_tp_mult")
    atr_tp_mult: float | None = (
        _validate_float_param(raw_atr_tp, "atr_tp_mult", 1e-6) if raw_atr_tp is not None else None
    )
    use_convex_trail = bool(cfg.get("use_convex_trail", True))
    trail_arm_atr = float(cfg.get("trail_arm_atr", 1.5))
    trail_dist_atr = float(cfg.get("trail_dist_atr", 2.5))
    convex_profit_atr = float(cfg.get("convex_profit_atr", 4.0))
    convex_trail_tighten_atr = float(cfg.get("convex_trail_tighten_atr", 1.8))

    sizing_mode = str(cfg.get("sizing_mode", "inv_vol")).lower()
    if sizing_mode not in ("inv_vol", "equal_notional", "vol_target"):
        raise ValueError(f"Unsupported sizing_mode: {sizing_mode!r} (allowed: inv_vol, equal_notional, vol_target)")
    risk_budget_pct = float(cfg.get("risk_budget_pct", 1.0))
    fixed_notional_pct = float(cfg.get("fixed_notional_pct", 20.0))
    target_ann_vol_pct = float(cfg.get("target_ann_vol_pct", 40.0))
    if not (math.isfinite(target_ann_vol_pct) and target_ann_vol_pct > 0.0):
        raise ValueError(f"target_ann_vol_pct must be finite and > 0, got {target_ann_vol_pct!r}")
    vol_lookback_bars = max(5, int(cfg.get("vol_lookback_bars", 60)))
    vol_ewma = bool(cfg.get("vol_ewma", True))
    vol_floor_ann_pct = max(1.0, float(cfg.get("vol_floor_ann_pct", 10.0)))
    max_position_notional_pct = float(cfg.get("max_position_notional_pct", 50.0))
    max_concurrent = max(1, int(cfg.get("max_concurrent_positions", 5)))
    cooldown_bars = max(0, int(cfg.get("cooldown_bars", 2)))

    enable_pyramiding = bool(cfg.get("enable_pyramiding", True))
    forbid_averaging_down = bool(cfg.get("forbid_averaging_down", True))
    if not forbid_averaging_down:
        forbid_averaging_down = True  # Hard structural invariant (VETO #9)
    pyramid_step_atr = float(cfg.get("pyramid_step_atr", 1.0))
    max_adds = max(0, int(cfg.get("max_adds", 2)))
    pyramid_size_scale = float(cfg.get("pyramid_size_scale", 0.5))
    breakeven_ratchet_on_add1 = bool(cfg.get("breakeven_ratchet_on_add1", True))
    max_hold_bars = int(cfg["max_hold_bars"]) if cfg.get("max_hold_bars") is not None else None
    eff_top_n = (
        int(universe_top_n)
        if universe_top_n is not None
        else (int(cfg["universe_top_n"]) if cfg.get("universe_top_n") is not None else None)
    )
    eff_min_age_days = (
        float(min_listing_age_days)
        if min_listing_age_days is not None
        else float(cfg.get("min_listing_age_days", 0.0) or 0.0)
    )

    taker_rate = float(taker_fee_bps) / 10_000.0
    slip_rate = float(slippage_bps) / 10_000.0

    fmap = funding_map or {}
    # Full market_ohlcv feeds read-only benchmarks & cash-regime; orders are restricted strictly to tradable_symbols (`M-04`)
    benchmark_dfs, xs_rank_map, req_htfs = prepare_kernel_causal_context(
        market_ohlcv, entry_filters, since_ms=since_ms, until_ms=until_ms
    )
    cash_risk_on_map = compute_causal_cash_regime_map(market_ohlcv, cash_regime_rule, until_ms=until_ms)
    raw_tradable = cfg.get("tradable_symbols") or cfg.get("universe_symbols")
    tradable_set = (
        {str(s).strip().upper() for s in raw_tradable if str(s).strip()}
        if isinstance(raw_tradable, (list, tuple, set)) and len(raw_tradable) > 0
        else None
    )
    sym_data: dict[str, dict[str, Any]] = {}
    ts_to_syms: dict[int, list[tuple[str, int]]] = defaultdict(list)

    if entry_primitive == "ema_cross":
        min_req_bars = max(3, slow_ema_span + 2)
    elif entry_primitive == "tsmom":
        eff_ts_lb = entry_lookback if tsmom_lookback is None else int(tsmom_lookback)
        min_req_bars = max(3, eff_ts_lb + 2)
    elif entry_primitive in ("bollinger_breakout", "bollinger_reversion"):
        min_req_bars = max(3, int(bb_period) + 2)
    elif entry_primitive in ("rsi_reversion", "rsi_momentum"):
        min_req_bars = max(3, int(rsi_period) + 2)
    else:
        min_req_bars = max(3, entry_lookback + 2)
    for sym, df in sorted(market_ohlcv.items()):
        if tradable_set is not None and sym.upper() not in tradable_set:
            continue
        if df is None or len(df) < min_req_bars:
            continue
        ordered = df.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        bar_sec = infer_bar_interval_sec(ordered)
        bar_ms = max(1_000, int(round(bar_sec * 1000.0)))
        feats = build_kernel_symbol_features(
            ordered,
            sym=sym,
            funding_df=fmap.get(sym),
            benchmark_dfs=benchmark_dfs,
            xs_rank_map=xs_rank_map,
            req_htfs=req_htfs,
            mtf_map=mtf_map,
        )

        ts_arr = ordered["ts_ms"].to_numpy(dtype=np.int64)
        o_s = ordered["open"].astype(float)
        h_s = ordered["high"].astype(float)
        l_s = ordered["low"].astype(float)
        c_s = ordered["close"].astype(float)

        # Strictly lagged completed-bar ATR & causal entry/exit primitive signals (bar t sees ONLY <= t-1!)
        sig_long, sig_short, atr_lag, atr_raw_arr = compute_cta_primitive_signals(
            ordered,
            entry_primitive=entry_primitive,
            entry_lookback=entry_lookback,
            atr_period=atr_period,
            pullback_atr=pullback_atr,
            z_entry=z_entry,
            fast_ema_span=fast_ema_span,
            slow_ema_span=slow_ema_span,
            rsi_period=rsi_period,
            rsi_long_threshold=rsi_long_threshold,
            rsi_short_threshold=rsi_short_threshold,
            rsi_signal_span=rsi_signal_span,
            rsi_mid=rsi_mid,
            bb_period=bb_period,
            bb_std=bb_std,
            bb_ddof=bb_ddof,
            bb_cross_back=bb_cross_back,
            trend_ma_period=trend_ma_period,
            trend_ma_type=trend_ma_type,
            tsmom_lookback=tsmom_lookback,
            rebalance_every_bars=rebalance_every_bars,
        )
        exit_long_sig, exit_short_sig = compute_cta_exit_signals(
            ordered,
            exit_primitive=exit_primitive,
            exit_ma_period=exit_ma_period,
            exit_ma_type=exit_ma_type,
            exit_ma_mode=exit_ma_mode,
            exit_fast_span=exit_fast_span,
            exit_slow_span=exit_slow_span,
            exit_lookback=exit_lookback,
            entry_primitive=entry_primitive,
            raw_sig_long=sig_long,
            raw_sig_short=sig_short,
            tsmom_lookback=(entry_lookback if tsmom_lookback is None else int(tsmom_lookback)),
            atr_period=atr_period,
            rebalance_every_bars=rebalance_every_bars,
        )

        # Strictly lagged annualized realized volatility for `sizing_mode == "vol_target"`
        c_safe = c_s.clip(lower=1e-9)
        log_r = np.log(c_safe / c_safe.shift(1).clip(lower=1e-9))
        bars_per_year = 365.0 * (86_400.0 / max(bar_sec, 1.0))
        min_vp = max(5, min(20, vol_lookback_bars))
        if vol_ewma:
            b_vol = log_r.ewm(com=vol_lookback_bars, adjust=False, min_periods=min_vp).std()
        else:
            b_vol = log_r.rolling(vol_lookback_bars, min_periods=min_vp).std()
        ann_vol_lag = (b_vol * math.sqrt(bars_per_year)).shift(1).to_numpy(dtype=float)

        mask_long = eval_filter_mask(entry_filters, feats, "LONG") if "LONG" in directions else np.zeros(len(ordered), dtype=bool)
        mask_short = eval_filter_mask(entry_filters, feats, "SHORT") if "SHORT" in directions else np.zeros(len(ordered), dtype=bool)

        fr_bar = np.zeros(len(ordered), dtype=float)
        if sym in fmap and fmap[sym] is not None and not fmap[sym].empty:
            fdf = fmap[sym].copy()
            fdf["_bts"] = (fdf["funding_time_ms"].astype("int64") // bar_ms) * bar_ms
            f_ser = fdf.groupby("_bts")["funding_rate"].sum()
            fr_bar = pd.Series(ts_arr).map(f_ser).fillna(0.0).to_numpy(dtype=float)
        elif "funding_rate" in ordered.columns:
            fr_bar = pd.to_numeric(ordered["funding_rate"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        qv_24h_lag = compute_causal_bar_qv_24h_lag(ordered, bar_sec)
        sym_data[sym] = {
            "ts": ts_arr,
            "first_ts_ms": int(ts_arr[0]),
            "qv_24h_lag": qv_24h_lag,
            "open": o_s.to_numpy(dtype=float),
            "high": h_s.to_numpy(dtype=float),
            "low": l_s.to_numpy(dtype=float),
            "close": c_s.to_numpy(dtype=float),
            "atr_lag": atr_lag,
            "atr_raw": atr_raw_arr,
            "ann_vol_lag": ann_vol_lag,
            "sig_long": sig_long & mask_long,
            "sig_short": sig_short & mask_short,
            "exit_long": exit_long_sig,
            "exit_short": exit_short_sig,
            "fr": fr_bar,
        }
        for i, t_val in enumerate(ts_arr):
            ti = int(t_val)
            if since_ms is not None and ti < since_ms:
                continue
            if until_ms is not None and ti >= until_ms:
                continue
            ts_to_syms[ti].append((sym, i))

    all_ts = sorted(ts_to_syms.keys())
    if not all_ts:
        empty_daily = build_daily_mtm_dataframe([], {}, initial_equity, benchmark_daily_rets=benchmark_daily_rets, warmup_end_ts_ms=warmup_end_ts_ms)
        summary = summarize_kernel_result([], empty_daily, initial_equity, [initial_equity], [initial_equity], 0.0, 0, 0, rf_annual_pct=rf_annual_pct)
        return {"sim_trades": [], "daily_mtm_df": empty_daily, "add_events": [], **summary}

    realized_equity = float(initial_equity)
    realized_eq_trace: list[float] = [realized_equity]
    worst_intraday_eq_trace: list[float] = [realized_equity]
    realized_daily_pnl: dict[str, float] = defaultdict(float)
    bar_mtm_rows: list[dict[str, Any]] = []

    open_pos: dict[str, dict[str, Any]] = {}
    cooldowns: dict[str, int] = {}
    last_close_px: dict[str, float] = {}
    sim_trades: list[dict[str, Any]] = []
    add_events: list[dict[str, Any]] = []
    trade_counter = 0
    total_turnover = 0.0

    def _close_trade(sym: str, pos: dict[str, Any], exit_ts: int, raw_exit_px: float, reason: str, charge_exit: bool = True) -> None:
        nonlocal realized_equity, trade_counter, total_turnover
        sdir = int(pos["dir"])
        qty = float(pos["qty"])
        ep = float(pos["entry_px"])
        eff_exit_px = raw_exit_px * (1.0 - sdir * slip_rate) if charge_exit else raw_exit_px
        exit_fee = qty * eff_exit_px * taker_rate if charge_exit else 0.0
        gross_pnl = sdir * qty * (eff_exit_px - ep)
        tot_fee = float(pos["entry_fee"]) + exit_fee
        funding_acc = float(pos["funding_acc"])
        net_pnl = gross_pnl - tot_fee + funding_acc

        realized_equity += gross_pnl - exit_fee
        if charge_exit:
            total_turnover += qty * eff_exit_px
        realized_daily_pnl[utc_day_str(exit_ts)] += net_pnl
        realized_eq_trace.append(realized_equity)

        trade_counter += 1
        sim_trades.append(
            {
                "trade_id": f"cta_{trade_counter:05d}",
                "symbol": sym,
                "direction": "LONG" if sdir == 1 else "SHORT",
                "arm_ts_ms": int(pos["open_ts_ms"]),
                "open_ts_ms": int(pos["open_ts_ms"]),
                "close_ts_ms": int(exit_ts),
                "entry_px": round(ep, 8),
                "initial_entry_px": round(float(pos["initial_entry_px"]), 8),
                "exit_px": round(eff_exit_px, 8),
                "qty": round(qty, 8),
                "notional_usd": round(qty * ep, 4),
                "rungs_filled": 1 + int(pos["adds_count"]),
                "adds_count": int(pos["adds_count"]),
                "final_stop_px": round(float(pos["stop_px"]), 8),
                "mae_pct": round(float(pos["mae_pct"]), 4),
                "gross_pnl_usd": round(gross_pnl, 6),
                "fee_usd": round(tot_fee, 6),
                "funding_usd": round(funding_acc, 6),
                "net_pnl_usd": round(net_pnl, 6),
                "exit_reason": reason,
            }
        )
        cooldowns[sym] = cooldown_bars

    for ts_ms in all_ts:
        bar_start_realized_eq = realized_equity
        bar_entry_fees = 0.0
        bar_worst_floating = 0.0
        entries_this_bar: list[tuple[str, int, dict[str, Any]]] = []

        # 1. Manage existing open positions FIRST (adverse open gap -> pending add at open[t] -> stop-first -> EOD updates)
        for sym, idx in ts_to_syms[ts_ms]:
            sd = sym_data[sym]
            o, h, l, c = float(sd["open"][idx]), float(sd["high"][idx]), float(sd["low"][idx]), float(sd["close"][idx])
            fr = float(sd["fr"][idx])
            atr_now = float(sd["atr_raw"][idx])
            last_close_px[sym] = c

            if sym in cooldowns:
                cooldowns[sym] -= 1
                if cooldowns[sym] <= 0:
                    del cooldowns[sym]

            if sym in open_pos:
                pos = open_pos[sym]
                sdir = int(pos["dir"])
                stop_px = float(pos["stop_px"])
                pos["bars_held"] += 1

                # Priority 1: Adverse open gap beyond stop_px -> exit strictly at open[t] (worse price!)
                if (sdir == 1 and o <= stop_px) or (sdir == -1 and o >= stop_px):
                    adv_mae = max(0.0, sdir * (float(pos["entry_px"]) - o) / max(float(pos["entry_px"]), 1e-12)) * 100.0
                    pos["mae_pct"] = max(float(pos["mae_pct"]), adv_mae)
                    bar_worst_floating += sdir * float(pos["qty"]) * (o - float(pos["entry_px"]))
                    _close_trade(sym, pos, ts_ms, o, "stop_loss_gap")
                    del open_pos[sym]
                    continue

                # Priority 2: Favorable open gap beyond fixed tp_px -> exit at open[t] BEFORE pending pyramid add
                tp_px = pos["tp_px"]
                if tp_px is not None and ((sdir == 1 and o >= tp_px) or (sdir == -1 and o <= tp_px)):
                    bar_worst_floating += sdir * float(pos["qty"]) * (o - float(pos["entry_px"]))
                    _close_trade(sym, pos, ts_ms, o, "take_profit_gap", charge_exit=True)
                    del open_pos[sym]
                    continue

                # Priority 2.5: Causal completed-bar (`<= t-1`) signal exit -> exit strictly at open[t]
                sig_exit_hit = (sdir == 1 and bool(sd["exit_long"][idx])) or (sdir == -1 and bool(sd["exit_short"][idx]))
                if sig_exit_hit:
                    bar_worst_floating += sdir * float(pos["qty"]) * (o - float(pos["entry_px"]))
                    _close_trade(sym, pos, ts_ms, o, "signal_exit", charge_exit=True)
                    del open_pos[sym]
                    if exit_primitive == "signal_flip" and cooldown_bars == 0:
                        cooldowns.pop(sym, None)
                        entries_this_bar.append((sym, idx, sd))
                    continue

                # Priority 3: Execute pending winning-side pyramid add STRICTLY at bar t+1 open[t]!
                if pos["pending_add"]:
                    pos["pending_add"] = False
                    # Strictly enforce forbid_averaging_down even across open gaps!
                    if (
                        enable_pyramiding
                        and pos["adds_count"] < max_adds
                        and sdir * (o - float(pos["entry_px"])) > 0.0
                        and sdir * (o - float(pos["last_add_px"])) > 0.0
                    ):
                        add_px = o * (1.0 + sdir * slip_rate)
                        tp_crossed_by_add = tp_px is not None and (
                            (sdir == 1 and add_px >= tp_px) or (sdir == -1 and add_px <= tp_px)
                        )
                        if not tp_crossed_by_add:
                            add_qty = float(pos["base_qty"]) * pyramid_size_scale
                            add_ntl = add_qty * add_px
                            max_tot_ntl = max(realized_equity, 1.0) * (max_position_notional_pct / 100.0) * (1.0 + max_adds * pyramid_size_scale)
                            cur_ntl = float(pos["qty"]) * add_px
                            if cur_ntl + add_ntl > max_tot_ntl and add_px > 0:
                                add_qty = max(0.0, (max_tot_ntl - cur_ntl) / add_px)
                                add_ntl = add_qty * add_px
                            if add_qty > 1e-12:
                                add_fee = add_ntl * taker_rate
                                realized_equity -= add_fee
                                bar_entry_fees += add_fee
                                total_turnover += add_ntl
                                new_qty = float(pos["qty"]) + add_qty
                                new_vwap = (float(pos["qty"]) * float(pos["entry_px"]) + add_qty * add_px) / new_qty
                                pos["qty"] = new_qty
                                pos["entry_px"] = new_vwap
                                pos["entry_fee"] = float(pos["entry_fee"]) + add_fee
                                pos["last_add_px"] = add_px
                                pos["adds_count"] += 1
                                # Breakeven ratchet on add #1: stop_px >= initial_entry_px (LONG) / <= initial_entry_px (SHORT)
                                if breakeven_ratchet_on_add1 and pos["adds_count"] == 1:
                                    init_ep = float(pos["initial_entry_px"])
                                    if sdir == 1:
                                        pos["stop_px"] = max(float(pos["stop_px"]), init_ep)
                                    else:
                                        pos["stop_px"] = min(float(pos["stop_px"]), init_ep)
                                    stop_px = float(pos["stop_px"])
                                add_events.append(
                                    {
                                        "symbol": sym,
                                        "add_ts_ms": ts_ms,
                                        "add_index": int(pos["adds_count"]),
                                        "add_px": round(add_px, 8),
                                        "initial_entry_px": round(float(pos["initial_entry_px"]), 8),
                                        "stop_px_after_add": round(float(pos["stop_px"]), 8),
                                    }
                                )

                # Priority 4: Intrabar stop-first check
                ep = float(pos["entry_px"])
                qty = float(pos["qty"])
                adv_px = l if sdir == 1 else h
                pos["mae_pct"] = max(float(pos["mae_pct"]), max(0.0, sdir * (ep - adv_px) / max(ep, 1e-12)) * 100.0)

                if (sdir == 1 and l <= stop_px) or (sdir == -1 and h >= stop_px):
                    bar_worst_floating += sdir * qty * (stop_px - ep)
                    reason = "trailing_stop" if pos["trail_armed"] else "init_sl"
                    _close_trade(sym, pos, ts_ms, stop_px, reason)
                    del open_pos[sym]
                    continue

                # Priority 5: Record worst intrabar dip BEFORE intrabar TP
                bar_worst_floating += sdir * qty * (adv_px - ep)

                # Priority 6: Intrabar fixed take-profit (full exit fee + slippage; skips close funding)
                if tp_px is not None and ((sdir == 1 and h >= tp_px) or (sdir == -1 and l <= tp_px)):
                    _close_trade(sym, pos, ts_ms, tp_px, "take_profit", charge_exit=True)
                    del open_pos[sym]
                    continue

                # Priority 7: Optional max hold exit
                if max_hold_bars is not None and pos["bars_held"] >= max_hold_bars:
                    _close_trade(sym, pos, ts_ms, c, "time_exit")
                    del open_pos[sym]
                    continue

                # Funding settlement at close[t]
                if fr != 0.0 and np.isfinite(fr):
                    f_cf = -sdir * fr * qty * c
                    pos["funding_acc"] += f_cf
                    realized_equity += f_cf

                # Priority 5: End-of-bar causal updates (STRICTLY effective for bar t+1!)
                cur_atr = atr_now if (np.isfinite(atr_now) and atr_now > 0) else float(pos["entry_atr"])
                pos["peak_px"] = max(float(pos["peak_px"]), h) if sdir == 1 else min(float(pos["peak_px"]), l)
                fav_dist = sdir * (float(pos["peak_px"]) - float(pos["initial_entry_px"]))

                if use_convex_trail:
                    if fav_dist >= trail_arm_atr * cur_atr:
                        pos["trail_armed"] = True
                    if pos["trail_armed"]:
                        eff_trail_mult = convex_trail_tighten_atr if fav_dist >= convex_profit_atr * cur_atr else trail_dist_atr
                        cand_stop = float(pos["peak_px"]) - sdir * eff_trail_mult * cur_atr
                        pos["stop_px"] = max(stop_px, cand_stop) if sdir == 1 else min(stop_px, cand_stop)

                # Queue winning-side pyramid add for next bar open[t+1] (STRICTLY forbid averaging down!)
                if (
                    enable_pyramiding
                    and pos["adds_count"] < max_adds
                    and sdir * (c - float(pos["last_add_px"])) >= pyramid_step_atr * cur_atr
                    and sdir * (c - float(pos["entry_px"])) > 0.0
                ):
                    pos["pending_add"] = True
            else:
                entries_this_bar.append((sym, idx, sd))

        # 2. Evaluate new entries strictly at open[t] from <= t-1 signals + causal cash-regime + liquidity-ranked Top-N (`RFC-CTA-RANK-UNIVERSE-05`)!
        risk_on_bar = bool(cash_risk_on_map.get(ts_ms, True)) if cash_risk_on_map else True
        eligible_universe_syms = resolve_causal_bar_universe(
            ts_to_syms[ts_ms],
            sym_data,
            ts_ms,
            universe_top_n=eff_top_n,
            min_listing_age_days=eff_min_age_days,
        )
        # Collect ALL candidate triggers FIRST, then sort deterministically by (-qv_24h_lag[t], sym) BEFORE allocating slots!
        cand_triggers: list[tuple[float, str, int, dict[str, Any], int]] = []
        if risk_on_bar and len(open_pos) < max_concurrent:
            for sym, idx, sd in entries_this_bar:
                if sym in cooldowns:
                    continue
                if eligible_universe_syms is not None and sym not in eligible_universe_syms:
                    continue
                want_long = bool(sd["sig_long"][idx])
                want_short = bool(sd["sig_short"][idx])
                if not want_long and not want_short:
                    continue
                sdir = 1 if want_long else -1
                qv_lag = float(sd["qv_24h_lag"][idx])
                if not np.isfinite(qv_lag):
                    qv_lag = 0.0
                cand_triggers.append((-qv_lag, sym, idx, sd, sdir))
            cand_triggers.sort(key=lambda item: (item[0], item[1]))

        # Snapshot pre-entry realized equity at open[t] so concurrent bar-t entries NEVER peek at
        # another symbol's bar-t intrabar stop-loss or entry fee!
        entry_open_equity = max(realized_equity, 1.0)
        for _, sym, idx, sd, sdir in cand_triggers:
            if len(open_pos) >= max_concurrent:
                break
            o, h, l, c = float(sd["open"][idx]), float(sd["high"][idx]), float(sd["low"][idx]), float(sd["close"][idx])
            atr_prev = float(sd["atr_lag"][idx])
            if o <= 0 or not np.isfinite(o):
                continue
            if not np.isfinite(atr_prev) or atr_prev <= 0:
                atr_prev = o * 0.02

            entry_px = o * (1.0 + sdir * slip_rate)
            if init_sl_atr is not None:
                stop_dist_atr = init_sl_atr * atr_prev
                if init_sl_pct is not None and init_sl_pct > 0:
                    stop_dist = min(stop_dist_atr, entry_px * (init_sl_pct / 100.0))
                else:
                    stop_dist = stop_dist_atr
            else:
                assert init_sl_pct is not None and init_sl_pct > 0
                stop_dist = entry_px * (init_sl_pct / 100.0)
            stop_dist = max(stop_dist, entry_px * 1e-4)
            stop_px = entry_px - sdir * stop_dist

            # Inv-vol risk-budget, vol-target (Moskowitz et al.), or fixed % equity sizing from causal open[t] equity
            cur_eq = entry_open_equity
            if sizing_mode == "equal_notional":
                raw_ntl = cur_eq * (fixed_notional_pct / 100.0)
                qty = raw_ntl / entry_px
            elif sizing_mode == "vol_target":
                ann_v = float(sd["ann_vol_lag"][idx])
                eff_v = max(ann_v, vol_floor_ann_pct / 100.0) if (np.isfinite(ann_v) and ann_v > 0.0) else 0.50
                raw_ntl = cur_eq * ((target_ann_vol_pct / 100.0) / eff_v) / float(max_concurrent)
                qty = raw_ntl / entry_px
            else:
                risk_usd = cur_eq * (risk_budget_pct / 100.0)
                qty = risk_usd / stop_dist
            max_ntl = cur_eq * (max_position_notional_pct / 100.0)
            if qty * entry_px > max_ntl:
                qty = max_ntl / entry_px
            if qty <= 1e-12:
                continue

            entry_ntl = qty * entry_px
            entry_fee = entry_ntl * taker_rate
            realized_equity -= entry_fee
            bar_entry_fees += entry_fee
            total_turnover += entry_ntl

            adv_px = l if sdir == 1 else h
            mae_entry = max(0.0, sdir * (entry_px - adv_px) / entry_px) * 100.0

            tp_px = (entry_px * (1.0 + sdir * fixed_tp_pct / 100.0)) if fixed_tp_pct is not None else None
            if atr_tp_mult is not None:
                atr_tp_px = entry_px + sdir * atr_tp_mult * atr_prev
                if atr_tp_px > 0.0:
                    if tp_px is None:
                        tp_px = atr_tp_px
                    else:
                        tp_px = min(tp_px, atr_tp_px) if sdir == 1 else max(tp_px, atr_tp_px)
            pos_obj = {
                "dir": sdir,
                "entry_px": entry_px,
                "initial_entry_px": entry_px,
                "last_add_px": entry_px,
                "qty": qty,
                "base_qty": qty,
                "entry_fee": entry_fee,
                "funding_acc": 0.0,
                "open_ts_ms": ts_ms,
                "stop_px": stop_px,
                "tp_px": tp_px,
                "entry_atr": atr_prev,
                "peak_px": h if sdir == 1 else l,
                "trail_armed": False,
                "pending_add": False,
                "adds_count": 0,
                "bars_held": 0,
                "mae_pct": mae_entry,
            }

            # IMMEDIATE ENTRY-BAR STOP-FIRST CHECK (VETO #9, Test #13!)
            if (sdir == 1 and l <= stop_px) or (sdir == -1 and h >= stop_px):
                bar_worst_floating += sdir * qty * (stop_px - entry_px)
                _close_trade(sym, pos_obj, ts_ms, stop_px, "init_sl_entrybar")
                continue

            bar_worst_floating += sdir * qty * (adv_px - entry_px)

            # Entry-bar intrabar TP strictly after SL-first & worst-dip recording (skips close[t] funding)
            if tp_px is not None and ((sdir == 1 and h >= tp_px) or (sdir == -1 and l <= tp_px)):
                _close_trade(sym, pos_obj, ts_ms, tp_px, "take_profit_entrybar", charge_exit=True)
                continue

            # Apply bar-t close funding settlement consistently to surviving newly opened positions (`VETO-04`)
            fr = float(sd["fr"][idx])
            if fr != 0.0 and np.isfinite(fr):
                f_cf = -sdir * fr * qty * c
                pos_obj["funding_acc"] += f_cf
                realized_equity += f_cf

            # Check entry-bar EOD trailing / pyramid queue strictly for bar t+1
            atr_now = float(sd["atr_raw"][idx])
            cur_atr = atr_now if (np.isfinite(atr_now) and atr_now > 0) else atr_prev
            fav_dist = sdir * (float(pos_obj["peak_px"]) - entry_px)
            if use_convex_trail and fav_dist >= trail_arm_atr * cur_atr:
                pos_obj["trail_armed"] = True
                eff_mult = convex_trail_tighten_atr if fav_dist >= convex_profit_atr * cur_atr else trail_dist_atr
                cand_stop = float(pos_obj["peak_px"]) - sdir * eff_mult * cur_atr
                pos_obj["stop_px"] = max(stop_px, cand_stop) if sdir == 1 else min(stop_px, cand_stop)
            if (
                enable_pyramiding
                and max_adds > 0
                and sdir * (c - entry_px) >= pyramid_step_atr * cur_atr
                and sdir * (c - entry_px) > 0.0
            ):
                pos_obj["pending_add"] = True

            open_pos[sym] = pos_obj

        # 3. Record bar-level EOD MTM & worst intrabar floating equity (`VETO-04`: zero double-counting!)
        close_floating = 0.0
        gross_exp = 0.0
        for sym, pos in open_pos.items():
            px = last_close_px.get(sym, float(pos["entry_px"]))
            close_floating += int(pos["dir"]) * float(pos["qty"]) * (px - float(pos["entry_px"]))
            gross_exp += float(pos["qty"]) * px

        mtm_eq = realized_equity + close_floating
        worst_eq = min(mtm_eq, bar_start_realized_eq - bar_entry_fees + bar_worst_floating, realized_equity)
        worst_intraday_eq_trace.append(worst_eq)
        bar_mtm_rows.append(
            {
                "ts_ms": ts_ms,
                "mtm_equity": mtm_eq,
                "active_positions_count": len(open_pos),
                "gross_exposure_pct": (gross_exp / max(mtm_eq, 1.0)) * 100.0,
                "cash_regime_on": len(open_pos) == 0,
            }
        )

    final_ts = all_ts[-1]
    for sym in sorted(list(open_pos.keys())):
        pos = open_pos.pop(sym)
        px = last_close_px.get(sym, float(pos["entry_px"]))
        _close_trade(sym, pos, final_ts, px, "end_of_window", charge_exit=False)

    daily_df = build_daily_mtm_dataframe(
        bar_mtm_rows,
        realized_daily_pnl,
        initial_equity,
        benchmark_daily_rets=benchmark_daily_rets,
        warmup_end_ts_ms=warmup_end_ts_ms,
    )
    summary = summarize_kernel_result(
        sim_trades=sim_trades,
        daily_df=daily_df,
        initial_equity=initial_equity,
        realized_equity_trace=realized_eq_trace,
        worst_intraday_equity_trace=worst_intraday_eq_trace,
        total_turnover_usd=total_turnover,
        start_ts_ms=all_ts[0],
        end_ts_ms=all_ts[-1],
        benchmark_daily_rets=benchmark_daily_rets,
        rf_annual_pct=rf_annual_pct,
    )
    return {
        "sim_trades": sim_trades,
        "daily_mtm_df": daily_df,
        "add_events": add_events,
        **summary,
    }
