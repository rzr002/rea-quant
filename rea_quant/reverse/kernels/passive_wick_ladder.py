"""Causal Passive Wick-Ladder Kernel (`FLAT -> ARMED -> OPEN -> COOLDOWN`, zero lookahead, stop-first)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import infer_bar_interval_sec
from rea_quant.reverse.kernels import (
    build_daily_mtm_dataframe,
    build_kernel_symbol_features,
    compute_causal_bar_qv_24h_lag,
    compute_causal_cash_regime_map,
    eval_filter_mask,
    prepare_kernel_causal_context,
    resolve_causal_bar_universe,
    summarize_kernel_result,
    utc_day_str,
    validate_entry_filters,
)


def run_passive_wick_ladder_kernel(
    market_ohlcv: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
    funding_map: dict[str, pd.DataFrame] | None = None,
    mtf_map: dict[str, dict[str, pd.DataFrame]] | None = None,
    timing: str = "next_bar_strict",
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
    """Run strictly causal bar-by-bar passive resting wick-ladder replication across symbols."""
    if timing not in ("next_bar_strict", "close_confirmed"):
        raise ValueError(f"Unsupported timing mode for passive_wick_ladder: {timing!r}")

    cfg = dict(params or {})
    entry_filters = validate_entry_filters(cfg.get("entry_filters"))
    directions = [str(d).upper() for d in (cfg.get("directions") or ["LONG", "SHORT"])]
    directions = [d for d in directions if d in ("LONG", "SHORT")] or ["LONG", "SHORT"]

    anchor_mode = str(cfg.get("anchor_mode", "open_bar"))
    if anchor_mode not in ("open_bar", "prev_close"):
        raise ValueError(f"anchor_mode must be 'open_bar' or 'prev_close', got {anchor_mode!r}")

    near_offset_pct = float(cfg.get("near_offset_pct", 1.5))
    rung_step_pct = float(cfg.get("rung_step_pct", 0.5))
    max_rungs = max(1, int(cfg.get("max_rungs", 5)))
    rung_notional_pct = float(cfg.get("rung_notional_pct_equity", 0.05))
    margin_per_rung_cap_pct = cfg.get("margin_per_rung_cap_pct_equity")
    if margin_per_rung_cap_pct is not None:
        rung_notional_pct = min(rung_notional_pct, float(margin_per_rung_cap_pct))
    max_concurrent = max(1, int(cfg.get("max_concurrent_positions", 5)))
    tp_pct = float(cfg.get("tp_pct", 1.5))
    price_stop_pct = float(cfg["price_stop_pct"]) if cfg.get("price_stop_pct") is not None else None
    equity_stop_pct = float(cfg["equity_stop_pct"]) if cfg.get("equity_stop_pct") is not None else None
    max_hold_bars = max(1, int(cfg["max_hold_bars"])) if cfg.get("max_hold_bars") is not None else 60
    exit_order_type = str(cfg.get("exit_order_type", "TAKER")).strip().upper()
    if exit_order_type not in ("MAKER", "TAKER"):
        raise ValueError(f"exit_order_type must be 'MAKER' or 'TAKER', got {exit_order_type!r}")
    tp_use_taker = exit_order_type != "MAKER"
    cash_regime_rule = cfg.get("cash_regime_rule") or cfg.get("regime_filter")
    cooldown_bars = max(0, int(cfg.get("cooldown_bars", 3)))
    cooldown_after_stop = max(cooldown_bars, int(cfg.get("cooldown_after_stop_bars", max(cooldown_bars, 10))))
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

    maker_rate = float(maker_fee_bps) / 10_000.0
    taker_rate = float(taker_fee_bps) / 10_000.0
    slip_rate = float(slippage_bps) / 10_000.0

    # Precompute strictly causal features (including Dev-volume benchmarks `bench0_*`) & aligned bar maps
    # Full market_ohlcv feeds read-only benchmarks & cash-regime; orders are restricted strictly to tradable_symbols (`M-04`)
    fmap = funding_map or {}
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

    for sym, df in sorted(market_ohlcv.items()):
        if tradable_set is not None and sym.upper() not in tradable_set:
            continue
        if df is None or len(df) < 3:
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

        # Build exact per-bar funding settlement series (0 on non-settlement bars)
        ts_arr = ordered["ts_ms"].to_numpy(dtype=np.int64)
        fr_bar = np.zeros(len(ordered), dtype=float)
        if sym in fmap and fmap[sym] is not None and not fmap[sym].empty:
            fdf = fmap[sym].copy()
            fdf["_bts"] = (fdf["funding_time_ms"].astype("int64") // bar_ms) * bar_ms
            f_ser = fdf.groupby("_bts")["funding_rate"].sum()
            fr_bar = pd.Series(ts_arr).map(f_ser).fillna(0.0).to_numpy(dtype=float)
        elif "funding_rate" in ordered.columns:
            fr_bar = pd.to_numeric(ordered["funding_rate"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

        mask_long = eval_filter_mask(entry_filters, feats, "LONG") if "LONG" in directions else np.zeros(len(ordered), dtype=bool)
        mask_short = eval_filter_mask(entry_filters, feats, "SHORT") if "SHORT" in directions else np.zeros(len(ordered), dtype=bool)

        qv_24h_lag = compute_causal_bar_qv_24h_lag(ordered, bar_sec)
        sym_data[sym] = {
            "ts": ts_arr,
            "first_ts_ms": int(ts_arr[0]),
            "qv_24h_lag": qv_24h_lag,
            "open": ordered["open"].to_numpy(dtype=float),
            "high": ordered["high"].to_numpy(dtype=float),
            "low": ordered["low"].to_numpy(dtype=float),
            "close": ordered["close"].to_numpy(dtype=float),
            "fr": fr_bar,
            "mask_long": mask_long,
            "mask_short": mask_short,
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
        return {"sim_trades": [], "daily_mtm_df": empty_daily, **summary}

    realized_equity = float(initial_equity)
    realized_eq_trace: list[float] = [realized_equity]
    worst_intraday_eq_trace: list[float] = [realized_equity]
    realized_daily_pnl: dict[str, float] = defaultdict(float)
    bar_mtm_rows: list[dict[str, Any]] = []

    open_pos: dict[str, dict[str, Any]] = {}
    cooldowns: dict[str, int] = {}
    last_close_px: dict[str, float] = {}
    sim_trades: list[dict[str, Any]] = []
    trade_counter = 0
    total_turnover = 0.0

    def _close_trade(sym: str, pos: dict[str, Any], exit_ts: int, raw_exit_px: float, reason: str, use_taker: bool = True) -> None:
        nonlocal realized_equity, trade_counter, total_turnover
        sdir = int(pos["dir"])
        qty = float(pos["qty"])
        ep = float(pos["entry_px"])
        eff_exit_px = raw_exit_px * (1.0 - sdir * slip_rate) if use_taker else raw_exit_px
        exit_fee = qty * eff_exit_px * (taker_rate if use_taker else maker_rate)
        gross_pnl = sdir * qty * (eff_exit_px - ep)
        tot_fee = float(pos["entry_fee"]) + exit_fee
        funding_acc = float(pos["funding_acc"])
        net_pnl = gross_pnl - tot_fee + funding_acc

        # Realized equity already had entry_fee subtracted & funding_acc added during holding
        realized_equity += gross_pnl - exit_fee
        total_turnover += qty * eff_exit_px
        day_k = utc_day_str(exit_ts)
        realized_daily_pnl[day_k] += net_pnl
        realized_eq_trace.append(realized_equity)

        trade_counter += 1
        sim_trades.append(
            {
                "trade_id": f"pwl_{trade_counter:05d}",
                "symbol": sym,
                "direction": "LONG" if sdir == 1 else "SHORT",
                "arm_ts_ms": int(pos["arm_ts_ms"]),
                "open_ts_ms": int(pos["open_ts_ms"]),
                "close_ts_ms": int(exit_ts),
                "entry_px": round(ep, 8),
                "exit_px": round(eff_exit_px, 8),
                "qty": round(qty, 8),
                "notional_usd": round(qty * ep, 4),
                "rungs_filled": int(pos["rungs_filled"]),
                "adds_count": max(0, int(pos["rungs_filled"]) - 1),
                "mae_pct": round(float(pos["mae_pct"]), 4),
                "gross_pnl_usd": round(gross_pnl, 6),
                "fee_usd": round(tot_fee, 6),
                "funding_usd": round(funding_acc, 6),
                "net_pnl_usd": round(net_pnl, 6),
                "exit_reason": reason,
            }
        )
        is_stop = reason.startswith(("stop_loss", "equity_stop"))
        cooldowns[sym] = cooldown_after_stop if is_stop else cooldown_bars

    for ts_ms in all_ts:
        bar_start_realized_eq = realized_equity
        bar_entry_fees = 0.0
        bar_worst_floating = 0.0
        entries_this_bar: list[tuple[str, int, dict[str, Any]]] = []

        # 1. Manage existing open positions and cooldowns FIRST
        for sym, idx in ts_to_syms[ts_ms]:
            sd = sym_data[sym]
            o, h, l, c = float(sd["open"][idx]), float(sd["high"][idx]), float(sd["low"][idx]), float(sd["close"][idx])
            fr = float(sd["fr"][idx])
            last_close_px[sym] = c

            if sym in cooldowns:
                cooldowns[sym] -= 1
                if cooldowns[sym] <= 0:
                    del cooldowns[sym]

            if sym in open_pos:
                pos = open_pos[sym]
                sdir = int(pos["dir"])
                ep = float(pos["entry_px"])
                qty = float(pos["qty"])
                stop_px = pos["stop_px"]
                tp_px = pos["tp_px"]
                pos["bars_held"] += 1

                adv_px = l if sdir == 1 else h
                mae_bar = max(0.0, sdir * (ep - adv_px) / ep) * 100.0
                pos["mae_pct"] = max(float(pos["mae_pct"]), mae_bar)

                # Priority 1: Adverse open gap beyond stop_px -> exit at open[t] (worse price!)
                if stop_px is not None and ((sdir == 1 and o <= stop_px) or (sdir == -1 and o >= stop_px)):
                    bar_worst_floating += sdir * qty * (o - ep)
                    _close_trade(sym, pos, ts_ms, o, "stop_loss_gap", use_taker=True)
                    del open_pos[sym]
                    continue

                # Priority 2: Intrabar stop-first (conservative whenever both SL and TP lie in [l, h])
                if stop_px is not None and ((sdir == 1 and l <= stop_px) or (sdir == -1 and h >= stop_px)):
                    bar_worst_floating += sdir * qty * (float(stop_px) - ep)
                    _close_trade(sym, pos, ts_ms, float(stop_px), "stop_loss", use_taker=True)
                    del open_pos[sym]
                    continue

                # Priority 3: Per-position equity stop
                if equity_stop_pct is not None and pos["open_equity"] > 0:
                    max_loss_usd = (equity_stop_pct / 100.0) * float(pos["open_equity"])
                    worst_loss_usd = -sdir * qty * (adv_px - ep)
                    if worst_loss_usd >= max_loss_usd and qty > 0:
                        eq_stop_px = ep - sdir * (max_loss_usd / qty)
                        # Honor open gap if open already worse
                        if (sdir == 1 and o < eq_stop_px) or (sdir == -1 and o > eq_stop_px):
                            eq_stop_px = o
                        bar_worst_floating += sdir * qty * (eq_stop_px - ep)
                        _close_trade(sym, pos, ts_ms, eq_stop_px, "equity_stop", use_taker=True)
                        del open_pos[sym]
                        continue

                bar_worst_floating += sdir * qty * (adv_px - ep)

                # Priority 4: Take profit (respects MAKER limit TP fee + 0 slip when configured; stops ALWAYS pay taker+slip!)
                if (sdir == 1 and h >= tp_px) or (sdir == -1 and l <= tp_px):
                    fill_tp = max(o, tp_px) if sdir == 1 else min(o, tp_px)
                    _close_trade(sym, pos, ts_ms, fill_tp, "take_profit", use_taker=tp_use_taker)
                    del open_pos[sym]
                    continue

                # Priority 5: Max hold time exit
                if pos["bars_held"] >= max_hold_bars:
                    _close_trade(sym, pos, ts_ms, c, "time_exit", use_taker=True)
                    del open_pos[sym]
                    continue

                # Apply exact funding cashflow if settlement occurs on bar t
                if fr != 0.0 and np.isfinite(fr):
                    f_cf = -sdir * fr * qty * c
                    pos["funding_acc"] += f_cf
                    realized_equity += f_cf
            else:
                entries_this_bar.append((sym, idx, sd))

        # 2. Evaluate new passive ladder fills strictly from open[t] or close[t-1] anchor & <= t-1 filters + cash-regime gate
        # Sort eligible armed symbols deterministically by (-qv_24h_lag[t], sym) BEFORE checking bar-t wick fills (ZERO intrabar peeking!)
        risk_on_bar = bool(cash_risk_on_map.get(ts_ms, True)) if cash_risk_on_map else True
        eligible_universe_syms = resolve_causal_bar_universe(
            ts_to_syms[ts_ms],
            sym_data,
            ts_ms,
            universe_top_n=eff_top_n,
            min_listing_age_days=eff_min_age_days,
        )
        armed_candidates: list[tuple[float, str, int, dict[str, Any], list[int]]] = []
        if risk_on_bar and len(open_pos) < max_concurrent:
            for sym, idx, sd in entries_this_bar:
                if sym in cooldowns:
                    continue
                if eligible_universe_syms is not None and sym not in eligible_universe_syms:
                    continue
                if anchor_mode == "prev_close" and idx < 1:
                    continue
                cand_dirs: list[int] = []
                if "SHORT" in directions and bool(sd["mask_short"][idx]):
                    cand_dirs.append(-1)
                if "LONG" in directions and bool(sd["mask_long"][idx]):
                    cand_dirs.append(1)
                if not cand_dirs:
                    continue
                qv_lag = float(sd["qv_24h_lag"][idx])
                if not np.isfinite(qv_lag):
                    qv_lag = 0.0
                armed_candidates.append((-qv_lag, sym, idx, sd, cand_dirs))
            armed_candidates.sort(key=lambda item: (item[0], item[1]))

        # Snapshot pre-entry realized equity at open[t] so concurrent bar-t entries NEVER peek at
        # another symbol's bar-t intrabar stop-loss or entry fee!
        entry_open_equity = max(realized_equity, 1.0)
        for _, sym, idx, sd, cand_dirs in armed_candidates:
            if len(open_pos) >= max_concurrent:
                break
            o, h, l, c = float(sd["open"][idx]), float(sd["high"][idx]), float(sd["low"][idx]), float(sd["close"][idx])
            anchor = o if anchor_mode == "open_bar" else float(sd["close"][idx - 1])
            if anchor <= 0 or not np.isfinite(anchor):
                continue

            # Check rung fills for first triggered direction on bar t
            chosen_dir = None
            filled_prices: list[float] = []
            for sdir in cand_dirs:
                rungs: list[float] = []
                for k in range(max_rungs):
                    off = (near_offset_pct + k * rung_step_pct) / 100.0
                    rpx = anchor * (1.0 - sdir * off)
                    if rpx <= 0:
                        continue
                    if sdir == -1 and h >= rpx:
                        rungs.append(o if o >= rpx else rpx)
                    elif sdir == 1 and l <= rpx:
                        rungs.append(o if o <= rpx else rpx)
                if rungs:
                    chosen_dir = sdir
                    filled_prices = rungs
                    break

            if chosen_dir is None or not filled_prices:
                continue

            open_eq = entry_open_equity
            rung_usd = max(1.0, open_eq * rung_notional_pct)
            qtys = [rung_usd / px for px in filled_prices]
            tot_qty = sum(qtys)
            tot_ntl = sum(q * px for q, px in zip(qtys, filled_prices))
            avg_ep = tot_ntl / max(tot_qty, 1e-12)
            entry_fee = tot_ntl * maker_rate
            realized_equity -= entry_fee
            bar_entry_fees += entry_fee
            total_turnover += tot_ntl

            stop_px = avg_ep * (1.0 - chosen_dir * price_stop_pct / 100.0) if price_stop_pct is not None else None
            tp_px = avg_ep * (1.0 + chosen_dir * tp_pct / 100.0)

            adv_px = l if chosen_dir == 1 else h
            mae_fill = max(0.0, chosen_dir * (avg_ep - adv_px) / avg_ep) * 100.0

            pos_obj = {
                "dir": chosen_dir,
                "entry_px": avg_ep,
                "qty": tot_qty,
                "rungs_filled": len(filled_prices),
                "entry_fee": entry_fee,
                "funding_acc": 0.0,
                "arm_ts_ms": ts_ms,
                "open_ts_ms": ts_ms,
                "open_equity": open_eq,
                "stop_px": stop_px,
                "tp_px": tp_px,
                "bars_held": 0,
                "mae_pct": mae_fill,
            }

            # FILL-BAR STOP-FIRST CHECK (MANDATORY under both timing modes! VETO #9)
            stop_hit_fill = stop_px is not None and (
                (chosen_dir == 1 and l <= stop_px) or (chosen_dir == -1 and h >= stop_px)
            )
            eq_stop_hit_fill = False
            eq_stop_px = None
            if not stop_hit_fill and equity_stop_pct is not None:
                max_loss_usd = (equity_stop_pct / 100.0) * open_eq
                if (-chosen_dir * tot_qty * (adv_px - avg_ep)) >= max_loss_usd and tot_qty > 0:
                    eq_stop_hit_fill = True
                    eq_stop_px = avg_ep - chosen_dir * (max_loss_usd / tot_qty)

            if stop_hit_fill:
                bar_worst_floating += chosen_dir * tot_qty * (float(stop_px) - avg_ep)
                _close_trade(sym, pos_obj, ts_ms, float(stop_px), "stop_loss", use_taker=True)
                continue
            if eq_stop_hit_fill and eq_stop_px is not None:
                bar_worst_floating += chosen_dir * tot_qty * (float(eq_stop_px) - avg_ep)
                _close_trade(sym, pos_obj, ts_ms, float(eq_stop_px), "equity_stop", use_taker=True)
                continue

            bar_worst_floating += chosen_dir * tot_qty * (adv_px - avg_ep)

            # FILL-BAR TP HANDLING (`VETO-01` causal close confirmation):
            # - next_bar_strict: NEVER triggers TP on fill bar (holds to t+1)!
            # - close_confirmed: causal ONLY iff close[t] itself crosses tp_px (zero intrabar H/L ordering lookahead)!
            tp_confirmed_at_close = (chosen_dir == 1 and c >= tp_px) or (chosen_dir == -1 and c <= tp_px)
            if timing == "close_confirmed" and tp_confirmed_at_close:
                _close_trade(sym, pos_obj, ts_ms, c, "take_profit_close_confirmed", use_taker=True)
                continue

            # Apply bar-t close funding settlement consistently to surviving newly opened positions (`VETO-04`)
            fr = float(sd["fr"][idx])
            if fr != 0.0 and np.isfinite(fr):
                f_cf = -chosen_dir * fr * tot_qty * c
                pos_obj["funding_acc"] += f_cf
                realized_equity += f_cf

            open_pos[sym] = pos_obj

        # 3. Record bar-level MTM & worst intrabar floating equity (`VETO-04`: zero double-counting of stopped trades!)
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

    # Mark-to-close any lingering positions on final bar so sim_trades reconcile cleanly
    final_ts = all_ts[-1]
    for sym in list(open_pos.keys()):
        pos = open_pos.pop(sym)
        px = last_close_px.get(sym, float(pos["entry_px"]))
        _close_trade(sym, pos, final_ts, px, "end_of_window", use_taker=True)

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
        **summary,
    }
