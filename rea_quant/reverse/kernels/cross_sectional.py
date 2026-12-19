"""Causal Qty-Exact Cross-Sectional Rotational & Beta-Neutral Long/Short Replication Kernel (`XS-V03-03`)."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import (
    CausalUniversePanel,
    build_causal_universe_panel,
)
from rea_quant.reverse.kernels import (
    build_daily_mtm_dataframe,
    summarize_kernel_result,
    utc_day_str,
)


ALLOWED_LONG_LEG_MODES = ("factor_rank", "liquidity_leader", "liquidity_leader_trend_gated")


def _cs_zscore_eligible(df: pd.DataFrame, eligible_mask: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-sectional per-row z-score strictly over eligible finite cells (preserving NaNs!)."""
    if df.empty:
        return df.copy()
    elig = eligible_mask.reindex_like(df).fillna(False).astype(bool).to_numpy(dtype=bool)
    vals = df.to_numpy(dtype=float, copy=False)
    valid = elig & np.isfinite(vals)
    counts = valid.sum(axis=1)
    safe_vals = np.where(valid, vals, 0.0)
    row_mean = np.divide(
        safe_vals.sum(axis=1),
        counts,
        out=np.zeros(len(df), dtype=float),
        where=counts > 0,
    )
    diff = np.where(valid, vals - row_mean[:, None], 0.0)
    row_var = np.divide(
        (diff * diff).sum(axis=1),
        counts,
        out=np.zeros(len(df), dtype=float),
        where=counts > 0,
    )
    row_std = np.sqrt(row_var)
    good_row = (counts >= 2) & (row_std > 1e-12)
    z_raw = np.divide(
        diff,
        row_std[:, None],
        out=np.zeros(vals.shape, dtype=float),
        where=good_row[:, None] & valid,
    )
    z_clipped = np.clip(z_raw, -3.0, 3.0)
    out = np.where(valid, np.where(good_row[:, None], z_clipped, 0.0), np.nan)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def compute_causal_xs_factor_panel(
    panel: CausalUniversePanel,
    factor_name: str = "vol_adj_skip14_2",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly lagged (`shift(1)`) cross-sectional factor scores & realized volatility panels.

    Every row at timestamp `t` uses ONLY completed bars `<= t - 1` (zero lookahead!).
    Returns `(scores_df, rvol_df)` indexed identically to `panel.close`.
    """
    close = panel.close.astype(float).clip(lower=1e-9)
    bars_per_day = max(1, int(round(86_400.0 / max(panel.bar_interval_sec, 1.0))))
    b1 = max(1, bars_per_day)
    b2 = max(1, 2 * bars_per_day)
    b3 = max(1, 3 * bars_per_day)
    b7 = max(1, 7 * bars_per_day)
    b14 = max(2, 14 * bars_per_day)
    b20 = max(2, 20 * bars_per_day)
    b30 = max(3, 30 * bars_per_day)

    # Strictly lag close & funding by 1 bar BEFORE computing any lookback return or vol!
    c_lag = close.shift(1)
    log_r = np.log(c_lag / c_lag.shift(1).clip(lower=1e-9))
    rvol_14d = log_r.rolling(b14, min_periods=max(2, min(b14, bars_per_day * 3))).std() * np.sqrt(float(b14))
    rvol_safe = rvol_14d.replace(0.0, np.nan)

    fname = factor_name.strip().lower()
    if fname == "ret_1d":
        scores = c_lag / c_lag.shift(b1).clip(lower=1e-9) - 1.0
    elif fname == "ret_3d":
        scores = c_lag / c_lag.shift(b3).clip(lower=1e-9) - 1.0
    elif fname == "skip14_2":
        scores = c_lag.shift(b2) / c_lag.shift(b14).clip(lower=1e-9) - 1.0
    elif fname == "vol_adj_skip14_2":
        raw_ret = c_lag.shift(b2) / c_lag.shift(b14).clip(lower=1e-9) - 1.0
        scores = raw_ret / rvol_safe
    elif fname == "ret_7d":
        scores = c_lag / c_lag.shift(b7).clip(lower=1e-9) - 1.0
    elif fname == "ret_14d":
        scores = c_lag / c_lag.shift(b14).clip(lower=1e-9) - 1.0
    elif fname == "ret_20d":
        scores = c_lag / c_lag.shift(b20).clip(lower=1e-9) - 1.0
    elif fname == "vol_adj_ret_14d":
        raw_ret = c_lag / c_lag.shift(b14).clip(lower=1e-9) - 1.0
        scores = raw_ret / rvol_safe
    elif fname == "ret_30d":
        scores = c_lag / c_lag.shift(b30).clip(lower=1e-9) - 1.0
    elif fname == "vol_adj_ret_30d":
        raw_ret = c_lag / c_lag.shift(b30).clip(lower=1e-9) - 1.0
        scores = raw_ret / rvol_safe
    elif fname == "lowvol_mom_30d":
        raw_ret30 = c_lag / c_lag.shift(b30).clip(lower=1e-9) - 1.0
        vadj30 = raw_ret30 / rvol_safe
        scores = 0.5 * _cs_zscore_eligible(-rvol_safe, panel.eligible_mask) + 0.5 * _cs_zscore_eligible(
            vadj30, panel.eligible_mask
        )
    elif fname == "liq_mom_carry_30d":
        raw_ret30 = c_lag / c_lag.shift(b30).clip(lower=1e-9) - 1.0
        vadj30 = raw_ret30 / rvol_safe
        qv_14d = panel.quote_volume.shift(1).rolling(b14, min_periods=b1).mean().clip(lower=0.0)
        log_qv = np.log1p(qv_14d)
        fr_7d_pos = panel.funding_rate.shift(1).rolling(b7, min_periods=1).sum().fillna(0.0).clip(lower=0.0)
        scores = (
            _cs_zscore_eligible(log_qv, panel.eligible_mask)
            + _cs_zscore_eligible(vadj30, panel.eligible_mask)
            + _cs_zscore_eligible(-fr_7d_pos, panel.eligible_mask)
        ) / 3.0
    elif fname == "funding_carry":
        # Prefer negative funding for longs / positive funding for shorts (trailing 3d funding sum, shifted 1 bar)
        scores = -panel.funding_rate.shift(1).rolling(b3, min_periods=1).sum()
    elif fname == "funding_carry_7d":
        # Weekly cross-sectional funding crowding factor (trailing 7d funding sum, shifted 1 bar)
        scores = -panel.funding_rate.shift(1).rolling(b7, min_periods=1).sum()
    else:
        raise ValueError(f"Unsupported cross-sectional factor: {factor_name!r}")

    return scores, rvol_14d


def _compute_causal_cash_regime_mask(
    panel: CausalUniversePanel,
    cash_rule: str | None,
) -> np.ndarray:
    """Evaluate optional 0-DOF benchmark-agnostic causal cash-regime rule (True = RISK_ON, False = CASH)."""
    n = len(panel.close)
    if not cash_rule or cash_rule.lower() == "none" or n == 0:
        return np.ones(n, dtype=bool)

    bars_per_day = max(1, int(round(86_400.0 / max(panel.bar_interval_sec, 1.0))))
    c_lag = panel.close.shift(1)

    rule = cash_rule.strip().lower()
    if rule == "universe_breadth_gt_50pct":
        sma20 = c_lag.rolling(max(2, 20 * bars_per_day), min_periods=max(2, 5 * bars_per_day)).mean()
        above = (c_lag > sma20).astype(float).where(panel.eligible_mask & sma20.notna() & c_lag.notna())
        breadth = above.mean(axis=1).fillna(1.0)
        return (breadth >= 0.50).to_numpy(dtype=bool)

    # Compute dimensionless boolean regime signals PER SYMBOL first (NEVER splice raw price levels across symbols!),
    # then select the strictly causal expanding cumulative-volume leader at each timestamp (`VETO-03`).
    exp_qv = panel.quote_volume.shift(1).fillna(0.0).cumsum()
    bench_idx = exp_qv.to_numpy().argmax(axis=1)

    if rule == "bench_gt_sma20":
        sma = c_lag.rolling(max(2, 20 * bars_per_day), min_periods=max(2, 5 * bars_per_day)).mean()
        valid = sma.notna().to_numpy() & c_lag.notna().to_numpy()
        sig_mat = np.where(valid, (c_lag > sma).to_numpy(dtype=bool), True)
        return sig_mat[np.arange(n), bench_idx]
    if rule == "bench_gt_sma50":
        sma = c_lag.rolling(max(2, 50 * bars_per_day), min_periods=max(2, 10 * bars_per_day)).mean()
        valid = sma.notna().to_numpy() & c_lag.notna().to_numpy()
        sig_mat = np.where(valid, (c_lag > sma).to_numpy(dtype=bool), True)
        return sig_mat[np.arange(n), bench_idx]
    if rule == "bench_ret_7d_gt_0":
        b7 = max(1, 7 * bars_per_day)
        ret7 = c_lag / c_lag.shift(b7).clip(lower=1e-9) - 1.0
        sig_mat = np.where(ret7.notna().to_numpy(), (ret7 > 0.0).to_numpy(dtype=bool), True)
        return sig_mat[np.arange(n), bench_idx]
    raise ValueError(f"Unsupported cash_regime_rule: {cash_rule!r}")


def run_cross_sectional_kernel(
    market_ohlcv: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
    funding_map: dict[str, pd.DataFrame] | None = None,
    manifest: dict[str, Any] | None = None,
    mode: str = "long_only",
    initial_equity: float = 10_000.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    since_ms: int | None = None,
    until_ms: int | None = None,
    universe_top_n: int = 80,
    timing_delay_bars: int = 0,
    benchmark_daily_rets: pd.Series | None = None,
    panel_override: CausalUniversePanel | None = None,
    explicit_targets_by_bar: dict[int, dict[str, float]] | None = None,
    rf_annual_pct: float = 4.0,
    warmup_end_ts_ms: int | None = None,
) -> dict[str, Any]:
    """Run qty-exact cross-sectional rotational or beta-neutral L/S causal replication.

    Invariants:
    - Exact signed quantities: `qty = target_notional / open_px`, so short notional `qty * px`
      expands linearly when price rallies (`VETO #10`).
    - Exact settlement funding: `-direction * funding_rate * qty * close_px` on every funding bar.
    - Exact delta-notional transaction costs: `|target_signed_qty - current_signed_qty| * open_px`.
    - Strictly causal ranking (`shift_bars >= 1`) & `next_bar_strict` execution at `open[t + timing_delay_bars]`.
    """
    if timing_delay_bars < 0:
        raise ValueError("timing_delay_bars must be >= 0")

    cfg = dict(params or {})
    factor_name = str(cfg.get("factor", "vol_adj_skip14_2"))
    raw_llm = cfg.get("long_leg_mode")
    long_leg_mode = str(raw_llm if raw_llm is not None else "factor_rank").strip().lower()
    if long_leg_mode not in ALLOWED_LONG_LEG_MODES:
        raise ValueError(
            f"Unsupported cross_sectional long_leg_mode: {raw_llm!r} (allowed: {ALLOWED_LONG_LEG_MODES})"
        )
    top_k_long = max(0, int(cfg.get("top_k_long", 5)))
    top_k_short = max(0, int(cfg.get("top_k_short", 5 if mode == "long_short_neutral" else 0)))
    if "hysteresis_buffer" in cfg and cfg["hysteresis_buffer"] is not None:
        hysteresis_buffer = max(0, int(cfg["hysteresis_buffer"]))
    elif cfg.get("keep_rank") is not None:
        ref_k = top_k_long if top_k_long > 0 else max(1, top_k_short)
        hysteresis_buffer = max(0, int(cfg["keep_rank"]) - ref_k)
    else:
        hysteresis_buffer = 2
    weighting = str(cfg.get("weighting", "equal")).lower()
    if weighting not in ("equal", "inv_vol"):
        raise ValueError(f"weighting must be 'equal' or 'inv_vol', got {weighting!r}")

    rebalance_interval_hours = max(1, int(cfg.get("rebalance_interval_hours", 24)))
    rebalance_hour_utc = int(cfg.get("rebalance_hour_utc", 0)) % 24
    vol_lookback_days = float(cfg.get("vol_lookback_days", 14.0))
    min_history_days = float(cfg["min_history_days"]) if cfg.get("min_history_days") is not None else None
    min_history_bars = int(cfg["min_history_bars"]) if cfg.get("min_history_bars") is not None else None
    short_funding_floor_3d_bps = cfg.get("short_funding_floor_3d_bps")
    max_abs_funding_8h_bps = cfg.get("max_abs_funding_8h_bps")
    min_long_score = float(cfg["min_long_score"]) if cfg.get("min_long_score") is not None else None
    max_short_score = float(cfg["max_short_score"]) if cfg.get("max_short_score") is not None else None
    raw_xs_tradable = cfg.get("tradable_symbols")
    xs_tradable_set = (
        {str(s).strip().upper() for s in raw_xs_tradable if str(s).strip()}
        if isinstance(raw_xs_tradable, (list, tuple, set)) and len(raw_xs_tradable) > 0
        else None
    )
    cash_rule = cfg.get("cash_regime_rule")
    raw_stop_pct = cfg.get("per_leg_stop_pct")
    if raw_stop_pct is None:
        raw_stop_pct = cfg.get("stop_loss_pct")
    if raw_stop_pct is None:
        raw_stop_pct = cfg.get("price_stop_pct")
    per_leg_stop_pct = float(raw_stop_pct) if (raw_stop_pct is not None and float(raw_stop_pct) > 0.0) else None

    # Strictly causal portfolio vol-targeting & drawdown throttle (`v0.3.2`: completed prior-day EOD returns ONLY!)
    raw_target_vol = cfg.get("target_ann_vol_pct")
    target_ann_vol_pct = float(raw_target_vol) if (raw_target_vol is not None and float(raw_target_vol) > 0.0) else None
    vol_target_lookback_days = max(10, int(cfg.get("vol_target_lookback_days", 20)))
    raw_dd_thr = cfg.get("dd_throttle_pct")
    dd_throttle_pct = float(raw_dd_thr) if (raw_dd_thr is not None and float(raw_dd_thr) > 0.0) else None
    dd_throttle_scale = max(0.1, min(1.0, float(cfg.get("dd_throttle_scale", 0.5))))

    gross_lev_cfg = float(cfg["gross_leverage"]) if cfg.get("gross_leverage") is not None else None
    if mode == "long_only":
        gross_long_target = float(cfg.get("gross_long_target", gross_lev_cfg if gross_lev_cfg is not None else 1.0))
        gross_short_target = 0.0
    elif mode == "long_short_neutral":
        if top_k_long == 0 and top_k_short > 0:
            gross_long_target = float(cfg.get("gross_long_target", 0.0))
            gross_short_target = float(cfg.get("gross_short_target", gross_lev_cfg if gross_lev_cfg is not None else 1.0))
        elif top_k_short == 0 and top_k_long > 0:
            gross_long_target = float(cfg.get("gross_long_target", gross_lev_cfg if gross_lev_cfg is not None else 1.0))
            gross_short_target = float(cfg.get("gross_short_target", 0.0))
        else:
            default_side = (gross_lev_cfg / 2.0) if gross_lev_cfg is not None else 0.5
            gross_long_target = float(cfg.get("gross_long_target", default_side))
            gross_short_target = float(cfg.get("gross_short_target", default_side))
    else:
        raise ValueError(f"Unsupported cross_sectional mode: {mode!r}")

    fee_rate = (float(taker_fee_bps) + float(slippage_bps)) / 10_000.0

    panel = panel_override or build_causal_universe_panel(
        market_ohlcv,
        funding_map=funding_map,
        manifest=manifest,
        top_n=universe_top_n,
        vol_lookback_days=vol_lookback_days,
        min_history_days=min_history_days,
        min_history_bars=min_history_bars,
        shift_bars=1,
    )
    if panel.close.empty:
        empty_daily = build_daily_mtm_dataframe([], {}, initial_equity, benchmark_daily_rets=benchmark_daily_rets, warmup_end_ts_ms=warmup_end_ts_ms)
        summary = summarize_kernel_result([], empty_daily, initial_equity, [initial_equity], [initial_equity], 0.0, 0, 0, rf_annual_pct=rf_annual_pct)
        return {"sim_trades": [], "daily_mtm_df": empty_daily, "bar_accounting": [], **summary}

    ts_all = panel.close.index.to_numpy(dtype=np.int64)
    syms = list(panel.close.columns)
    n_bars = len(ts_all)
    bars_per_day = max(1, int(round(86_400.0 / max(panel.bar_interval_sec, 1.0))))

    leader_qv_mat: np.ndarray | None = None
    leader_bull_mat: np.ndarray | None = None
    if explicit_targets_by_bar is None:
        scores_df, rvol_df = compute_causal_xs_factor_panel(panel, factor_name=factor_name)
        scores_mat = scores_df.to_numpy(dtype=float)
        rvol_mat = rvol_df.to_numpy(dtype=float)
        elig_mat = panel.eligible_mask.to_numpy(dtype=bool)
        # Trailing 3d & 8h cumulative funding (strictly lagged by 1 bar!) for funding guards
        b3 = max(1, 3 * bars_per_day)
        b8h = max(1, int(round(8.0 * 3600.0 / max(panel.bar_interval_sec, 1.0))))
        fr_3d_mat = panel.funding_rate.shift(1).rolling(b3, min_periods=1).sum().fillna(0.0).to_numpy(dtype=float)
        fr_8h_mat = panel.funding_rate.shift(1).rolling(b8h, min_periods=1).sum().fillna(0.0).to_numpy(dtype=float)
        risk_on_mask = _compute_causal_cash_regime_mask(panel, cash_rule)
        if long_leg_mode != "factor_rank":
            b30 = max(3, 30 * bars_per_day)
            leader_qv_mat = (
                panel.quote_volume.shift(1).fillna(0.0).rolling(b30, min_periods=1).sum().to_numpy(dtype=float)
            )
        if long_leg_mode == "liquidity_leader_trend_gated":
            c_lag = panel.close.astype(float).clip(lower=1e-9).shift(1)
            ema50_df = c_lag.ewm(
                span=max(2, 50 * bars_per_day),
                adjust=False,
                min_periods=max(2, 10 * bars_per_day),
            ).mean()
            valid_ema = ema50_df.notna().to_numpy() & c_lag.notna().to_numpy()
            leader_bull_mat = np.where(valid_ema, (c_lag > ema50_df).to_numpy(dtype=bool), True)
    else:
        scores_mat = np.zeros((n_bars, len(syms)), dtype=float)
        rvol_mat = np.ones((n_bars, len(syms)), dtype=float)
        elig_mat = np.ones((n_bars, len(syms)), dtype=bool)
        fr_3d_mat = np.zeros((n_bars, len(syms)), dtype=float)
        fr_8h_mat = np.zeros((n_bars, len(syms)), dtype=float)
        risk_on_mask = np.ones(n_bars, dtype=bool)

    open_mat = panel.open.to_numpy(dtype=float)
    high_mat = panel.high.to_numpy(dtype=float)
    low_mat = panel.low.to_numpy(dtype=float)
    close_mat = panel.close.to_numpy(dtype=float)
    fr_mat = panel.funding_rate.to_numpy(dtype=float)

    # Determine evaluation range [eval_start_i, eval_end_i) while preserving pre-since warmup!
    eval_indices = [
        i
        for i in range(n_bars)
        if (since_ms is None or int(ts_all[i]) >= since_ms) and (until_ms is None or int(ts_all[i]) < until_ms)
    ]
    if not eval_indices:
        empty_daily = build_daily_mtm_dataframe([], {}, initial_equity, benchmark_daily_rets=benchmark_daily_rets, warmup_end_ts_ms=warmup_end_ts_ms)
        summary = summarize_kernel_result([], empty_daily, initial_equity, [initial_equity], [initial_equity], 0.0, 0, 0, rf_annual_pct=rf_annual_pct)
        return {"sim_trades": [], "daily_mtm_df": empty_daily, "bar_accounting": [], **summary}

    # Build scheduled rebalance bar indices (strictly causal: signal computed at `sig_i`, executed at `sig_i + timing_delay_bars`)
    rebal_step_ms = rebalance_interval_hours * 3_600_000
    rebal_exec_to_sig: dict[int, int] = {}
    if explicit_targets_by_bar is not None:
        for b_i in explicit_targets_by_bar:
            if 0 <= b_i < n_bars:
                rebal_exec_to_sig[b_i] = b_i
    else:
        last_rebal_ts: int | None = None
        for i in eval_indices:
            ti = int(ts_all[i])
            dt_i = datetime.fromtimestamp(ti / 1000.0, tz=timezone.utc)
            if rebalance_interval_hours >= 24:
                is_slot = (dt_i.hour == rebalance_hour_utc and dt_i.minute == 0) or (panel.bar_interval_sec >= 86_400.0)
            else:
                is_slot = ((ti // 3_600_000) % rebalance_interval_hours == (rebalance_hour_utc % rebalance_interval_hours))
            if is_slot and (last_rebal_ts is None or (ti - last_rebal_ts) >= int(rebal_step_ms * 0.8)):
                exec_i = i + timing_delay_bars
                if exec_i <= eval_indices[-1]:
                    rebal_exec_to_sig[exec_i] = i
                    last_rebal_ts = ti

    realized_equity = float(initial_equity)
    realized_eq_trace: list[float] = [realized_equity]
    worst_intraday_eq_trace: list[float] = [realized_equity]
    realized_daily_pnl: dict[str, float] = defaultdict(float)
    bar_mtm_rows: list[dict[str, Any]] = []
    bar_accounting: list[dict[str, Any]] = []
    daily_holdings: dict[str, dict[str, Any]] = {}

    open_pos: dict[str, dict[str, Any]] = {}
    sim_trades: list[dict[str, Any]] = []
    trade_counter = 0
    total_turnover = 0.0
    last_valid_px: dict[str, float] = {}

    # Strictly causal completed-prior-day EOD NAV history for vol-targeting & drawdown throttling (`shift(1)`)
    completed_eod_eqs: list[float] = []
    completed_daily_rets: list[float] = []
    prev_peak_eod_eq = float(initial_equity)
    cur_day_str: str | None = None
    cur_day_last_mtm_eq = float(initial_equity)
    dd_throttled = False
    last_vol_scale = 1.0
    last_eff_risk_scale = 1.0

    sym_to_col = {s: j for j, s in enumerate(syms)}

    def _record_closed_leg(
        sym: str,
        pos: dict[str, Any],
        exit_ts: int,
        exit_px: float,
        close_qty: float,
        exit_fee: float,
        reason: str,
    ) -> None:
        nonlocal trade_counter
        sdir = int(pos["dir"])
        ep = float(pos["entry_px"])
        frac = min(1.0, close_qty / max(float(pos["qty"]), 1e-12))
        entry_fee_part = float(pos["entry_fee"]) * frac
        funding_part = float(pos["funding_acc"]) * frac
        gross_pnl = sdir * close_qty * (exit_px - ep)
        tot_fee = entry_fee_part + exit_fee
        net_pnl = gross_pnl - tot_fee + funding_part
        realized_daily_pnl[utc_day_str(exit_ts)] += net_pnl
        trade_counter += 1
        sim_trades.append(
            {
                "trade_id": f"xs_{trade_counter:05d}",
                "symbol": sym,
                "direction": "LONG" if sdir == 1 else "SHORT",
                "arm_ts_ms": int(pos["open_ts_ms"]),
                "open_ts_ms": int(pos["open_ts_ms"]),
                "close_ts_ms": int(exit_ts),
                "entry_px": round(ep, 8),
                "exit_px": round(exit_px, 8),
                "qty": round(close_qty, 8),
                "notional_usd": round(close_qty * ep, 4),
                "rungs_filled": 1,
                "adds_count": 0,
                "mae_pct": round(float(pos["mae_pct"]), 4),
                "gross_pnl_usd": round(gross_pnl, 6),
                "fee_usd": round(tot_fee, 6),
                "funding_usd": round(funding_part, 6),
                "net_pnl_usd": round(net_pnl, 6),
                "exit_reason": reason,
            }
        )

    def _compute_side_weights(selected_cols: list[int], sig_i: int, gross_target: float) -> dict[str, float]:
        if not selected_cols or gross_target <= 0:
            return {}
        if weighting == "inv_vol":
            inv_vols = []
            for c_idx in selected_cols:
                rv = float(rvol_mat[sig_i, c_idx])
                inv_vols.append(1.0 / max(rv, 0.01) if (np.isfinite(rv) and rv > 0) else 1.0)
            s_iv = sum(inv_vols)
            return {syms[c_idx]: gross_target * (iv / s_iv) for c_idx, iv in zip(selected_cols, inv_vols)}
        w = gross_target / len(selected_cols)
        return {syms[c_idx]: w for c_idx in selected_cols}

    for i in eval_indices:
        ts_ms = int(ts_all[i])
        day_k = utc_day_str(ts_ms)
        # Finalize strictly completed prior UTC day's EOD NAV BEFORE evaluating bar i (`shift(1)` causality!)
        if cur_day_str is not None and day_k != cur_day_str:
            prev_ref_eq = completed_eod_eqs[-1] if completed_eod_eqs else float(initial_equity)
            day_ret = (cur_day_last_mtm_eq / max(prev_ref_eq, 1e-9)) - 1.0
            completed_eod_eqs.append(cur_day_last_mtm_eq)
            completed_daily_rets.append(day_ret)
            if cur_day_last_mtm_eq > prev_peak_eod_eq:
                prev_peak_eod_eq = cur_day_last_mtm_eq
        cur_day_str = day_k

        # Update last known valid prices for open positions
        for s, j in sym_to_col.items():
            op = float(open_mat[i, j])
            if np.isfinite(op) and op > 0:
                last_valid_px[s] = op

        # 1. Rebalance at bar open[i] using strictly causal signal at sig_i (<= i)
        if i in rebal_exec_to_sig:
            sig_i = rebal_exec_to_sig[i]
            # Mark open equity at current bar open[i]
            mtm_open_eq = realized_equity
            for s, pos in open_pos.items():
                j = sym_to_col[s]
                px_o = float(open_mat[i, j])
                if not np.isfinite(px_o) or px_o <= 0:
                    px_o = last_valid_px.get(s, float(pos["entry_px"]))
                mtm_open_eq += int(pos["dir"]) * float(pos["qty"]) * (px_o - float(pos["entry_px"]))
            mtm_open_eq = max(mtm_open_eq, 0.0)

            # Causal portfolio vol-targeting (de-risk only: [0.25, 1.0]) & hysteresis DD throttle (`v0.3.2`)
            vol_scale = 1.0
            if target_ann_vol_pct is not None and len(completed_daily_rets) >= 10:
                win_rets = np.asarray(completed_daily_rets[-vol_target_lookback_days:], dtype=float)
                rv_std = float(np.std(win_rets, ddof=1)) if len(win_rets) >= 2 else 0.0
                rv_ann = rv_std * math.sqrt(365.0) * 100.0
                if np.isfinite(rv_ann) and rv_ann > target_ann_vol_pct:
                    vol_scale = max(0.25, min(1.0, target_ann_vol_pct / rv_ann))

            if dd_throttle_pct is not None and completed_eod_eqs and prev_peak_eod_eq > 1e-9:
                prior_dd_pct = (completed_eod_eqs[-1] / prev_peak_eod_eq - 1.0) * 100.0
                if (not dd_throttled) and prior_dd_pct <= -abs(dd_throttle_pct):
                    dd_throttled = True
                elif dd_throttled and prior_dd_pct >= -0.5 * abs(dd_throttle_pct):
                    dd_throttled = False

            eff_risk_scale = vol_scale * (dd_throttle_scale if dd_throttled else 1.0)
            last_vol_scale = vol_scale
            last_eff_risk_scale = eff_risk_scale

            target_weights: dict[str, float] = {}  # signed weight: +long, -short
            if explicit_targets_by_bar is not None:
                target_weights = {
                    k: float(v) * eff_risk_scale for k, v in explicit_targets_by_bar[i].items() if k in sym_to_col
                }
            elif bool(risk_on_mask[sig_i]) and mtm_open_eq > 0:
                # Eligible symbols with finite causal score AND finite open[i] price
                max_fr8_dec = (
                    abs(float(max_abs_funding_8h_bps)) / 10_000.0
                    if max_abs_funding_8h_bps is not None
                    else None
                )
                valid_cols = [
                    j
                    for j in range(len(syms))
                    if bool(elig_mat[sig_i, j])
                    and (xs_tradable_set is None or syms[j].upper() in xs_tradable_set)
                    and np.isfinite(scores_mat[sig_i, j])
                    and np.isfinite(open_mat[i, j])
                    and open_mat[i, j] > 0
                    and (max_fr8_dec is None or abs(float(fr_8h_mat[sig_i, j])) <= max_fr8_dec)
                ]
                ranked_desc = sorted(valid_cols, key=lambda j: (-float(scores_mat[sig_i, j]), syms[j]))
                ranked_asc = sorted(valid_cols, key=lambda j: (float(scores_mat[sig_i, j]), syms[j]))

                # Long selection: factor_rank (with hysteresis + optional abs-momentum floor) OR rolling-30d causal liquidity_leader
                long_sel: list[int] = []
                if gross_long_target > 0 and top_k_long > 0:
                    if long_leg_mode == "factor_rank":
                        long_pool = (
                            [j for j in ranked_desc if float(scores_mat[sig_i, j]) > min_long_score]
                            if min_long_score is not None
                            else ranked_desc
                        )
                        cur_longs = {sym_to_col[s] for s, p in open_pos.items() if p["dir"] == 1}
                        rank_pos_desc = {j: r + 1 for r, j in enumerate(long_pool)}
                        keep_l = [j for j in long_pool if j in cur_longs and rank_pos_desc[j] <= top_k_long + hysteresis_buffer]
                        long_sel = keep_l[:top_k_long]
                        for j in long_pool:
                            if len(long_sel) >= top_k_long:
                                break
                            if j not in long_sel:
                                long_sel.append(j)
                    else:
                        assert leader_qv_mat is not None
                        leader_cands = [
                            j
                            for j in range(len(syms))
                            if bool(elig_mat[sig_i, j])
                            and (xs_tradable_set is None or syms[j].upper() in xs_tradable_set)
                            and np.isfinite(open_mat[i, j])
                            and open_mat[i, j] > 0
                            and np.isfinite(leader_qv_mat[sig_i, j])
                            and float(leader_qv_mat[sig_i, j]) > 0.0
                            and (max_fr8_dec is None or abs(float(fr_8h_mat[sig_i, j])) <= max_fr8_dec)
                        ]
                        leader_cands.sort(key=lambda j: (-float(leader_qv_mat[sig_i, j]), syms[j]))
                        long_sel = leader_cands[:top_k_long]

                # Short selection with hysteresis buffer + optional short_funding_floor_3d_bps / max_short_score
                # Disjoint Short Pool: ALWAYS exclude `long_set = set(long_sel)` (even when trend-gated bearish!)
                short_sel: list[int] = []
                if gross_short_target > 0 and top_k_short > 0:
                    long_set = set(long_sel)
                    short_pool = [j for j in ranked_asc if j not in long_set]
                    if max_short_score is not None:
                        short_pool = [j for j in short_pool if float(scores_mat[sig_i, j]) < max_short_score]
                    if short_funding_floor_3d_bps is not None:
                        floor_dec = float(short_funding_floor_3d_bps) / 10_000.0
                        short_pool = [j for j in short_pool if float(fr_3d_mat[sig_i, j]) >= floor_dec]
                    cur_shorts = {sym_to_col[s] for s, p in open_pos.items() if p["dir"] == -1}
                    rank_pos_asc = {j: r + 1 for r, j in enumerate(short_pool)}
                    keep_s = [j for j in short_pool if j in cur_shorts and rank_pos_asc[j] <= top_k_short + hysteresis_buffer]
                    short_sel = keep_s[:top_k_short]
                    for j in short_pool:
                        if len(short_sel) >= top_k_short:
                            break
                        if j not in short_sel:
                            short_sel.append(j)

                for s, w in _compute_side_weights(long_sel, sig_i, gross_long_target * eff_risk_scale).items():
                    if long_leg_mode == "liquidity_leader_trend_gated" and leader_bull_mat is not None:
                        if not bool(leader_bull_mat[sig_i, sym_to_col[s]]):
                            target_weights[s] = (-0.5 * w) if mode == "long_short_neutral" else 0.0
                            continue
                    target_weights[s] = w
                for s, w in _compute_side_weights(short_sel, sig_i, gross_short_target * eff_risk_scale).items():
                    target_weights[s] = -w

            # Convert target signed weights -> exact signed quantities at open[i]
            target_signed_qty: dict[str, float] = {}
            for s, sw in target_weights.items():
                if abs(sw) <= 1e-12:
                    continue
                j = sym_to_col[s]
                px_o = float(open_mat[i, j])
                if np.isfinite(px_o) and px_o > 0 and mtm_open_eq > 0:
                    target_signed_qty[s] = (sw * mtm_open_eq) / px_o

            # Execute exact delta-quantity rebalance (fees strictly on |target_qty - current_qty| * open_px!)
            for s in sorted(set(open_pos.keys()) | set(target_signed_qty.keys())):
                j = sym_to_col[s]
                px_o = float(open_mat[i, j])
                if not np.isfinite(px_o) or px_o <= 0:
                    px_o = last_valid_px.get(s, float(open_pos[s]["entry_px"]) if s in open_pos else 0.0)
                if px_o <= 0:
                    continue

                cur_pos = open_pos.get(s)
                cur_sq = (int(cur_pos["dir"]) * float(cur_pos["qty"])) if cur_pos else 0.0
                tgt_sq = float(target_signed_qty.get(s, 0.0))
                delta_sq = tgt_sq - cur_sq
                if abs(delta_sq) <= 1e-12:
                    continue

                delta_notional = abs(delta_sq) * px_o
                delta_fee = delta_notional * fee_rate
                realized_equity -= delta_fee
                total_turnover += delta_notional

                if cur_pos is None:
                    # Brand-new open position
                    open_pos[s] = {
                        "dir": 1 if tgt_sq > 0 else -1,
                        "qty": abs(tgt_sq),
                        "entry_px": px_o,
                        "open_ts_ms": ts_ms,
                        "entry_fee": delta_fee,
                        "funding_acc": 0.0,
                        "mae_pct": 0.0,
                    }
                elif abs(tgt_sq) <= 1e-12:
                    # Full close
                    close_q = float(cur_pos["qty"])
                    realized_equity += int(cur_pos["dir"]) * close_q * (px_o - float(cur_pos["entry_px"]))
                    _record_closed_leg(s, cur_pos, ts_ms, px_o, close_q, delta_fee, "rebalance_exit")
                    del open_pos[s]
                elif (cur_sq > 0 and tgt_sq > 0) or (cur_sq < 0 and tgt_sq < 0):
                    # Same direction: resize
                    if abs(tgt_sq) > abs(cur_sq):
                        add_q = abs(tgt_sq) - abs(cur_sq)
                        new_q = abs(tgt_sq)
                        new_vwap = (float(cur_pos["qty"]) * float(cur_pos["entry_px"]) + add_q * px_o) / new_q
                        cur_pos["qty"] = new_q
                        cur_pos["entry_px"] = new_vwap
                        cur_pos["entry_fee"] = float(cur_pos["entry_fee"]) + delta_fee
                    else:
                        red_q = abs(cur_sq) - abs(tgt_sq)
                        realized_equity += int(cur_pos["dir"]) * red_q * (px_o - float(cur_pos["entry_px"]))
                        frac_rem = abs(tgt_sq) / max(float(cur_pos["qty"]), 1e-12)
                        _record_closed_leg(s, cur_pos, ts_ms, px_o, red_q, delta_fee, "rebalance_trim")
                        cur_pos["qty"] = abs(tgt_sq)
                        cur_pos["entry_fee"] = float(cur_pos["entry_fee"]) * frac_rem
                        cur_pos["funding_acc"] = float(cur_pos["funding_acc"]) * frac_rem
                else:
                    # Direction flip: close old + open new
                    old_q = float(cur_pos["qty"])
                    new_q = abs(tgt_sq)
                    close_fee = delta_fee * (old_q / max(old_q + new_q, 1e-12))
                    open_fee = delta_fee - close_fee
                    realized_equity += int(cur_pos["dir"]) * old_q * (px_o - float(cur_pos["entry_px"]))
                    _record_closed_leg(s, cur_pos, ts_ms, px_o, old_q, close_fee, "rebalance_flip")
                    open_pos[s] = {
                        "dir": 1 if tgt_sq > 0 else -1,
                        "qty": new_q,
                        "entry_px": px_o,
                        "open_ts_ms": ts_ms,
                        "entry_fee": open_fee,
                        "funding_acc": 0.0,
                        "mae_pct": 0.0,
                    }
            realized_eq_trace.append(realized_equity)

        # 2. Per-leg intrabar hard stop (adverse open-gap + intrabar stop-first) & worst MTM (`v0.3.1`)
        post_rebal_realized_eq = realized_equity
        worst_floating = 0.0
        for s in sorted(list(open_pos.keys())):
            pos = open_pos[s]
            j = sym_to_col[s]
            sdir = int(pos["dir"])
            ep = float(pos["entry_px"])
            qty = float(pos["qty"])
            px_o = float(open_mat[i, j])
            if not np.isfinite(px_o) or px_o <= 0:
                px_o = last_valid_px.get(s, ep)
            adv_px = float(low_mat[i, j]) if sdir == 1 else float(high_mat[i, j])
            if not np.isfinite(adv_px) or adv_px <= 0:
                adv_px = last_valid_px.get(s, ep)

            if per_leg_stop_pct is not None and ep > 0 and qty > 0:
                stop_px = ep * (1.0 - sdir * per_leg_stop_pct / 100.0)
                # Priority A: Adverse open gap beyond stop_px on carried position -> exit at open[i]
                if int(pos["open_ts_ms"]) < ts_ms and (
                    (sdir == 1 and px_o <= stop_px) or (sdir == -1 and px_o >= stop_px)
                ):
                    gap_mae = max(0.0, sdir * (ep - px_o) / max(ep, 1e-12)) * 100.0
                    pos["mae_pct"] = max(float(pos["mae_pct"]), gap_mae)
                    exit_fee = qty * px_o * fee_rate
                    pnl_step = sdir * qty * (px_o - ep) - exit_fee
                    realized_equity += pnl_step
                    total_turnover += qty * px_o
                    worst_floating += pnl_step
                    _record_closed_leg(s, pos, ts_ms, px_o, qty, exit_fee, "stop_loss_gap")
                    realized_eq_trace.append(realized_equity)
                    del open_pos[s]
                    continue

                # Priority B: Intrabar stop-first (applies to BOTH newly opened & carried legs!)
                if (sdir == 1 and adv_px <= stop_px) or (sdir == -1 and adv_px >= stop_px):
                    pos["mae_pct"] = max(float(pos["mae_pct"]), float(per_leg_stop_pct))
                    exit_fee = qty * stop_px * fee_rate
                    pnl_step = sdir * qty * (stop_px - ep) - exit_fee
                    realized_equity += pnl_step
                    total_turnover += qty * stop_px
                    worst_floating += pnl_step
                    _record_closed_leg(s, pos, ts_ms, stop_px, qty, exit_fee, "stop_loss")
                    realized_eq_trace.append(realized_equity)
                    del open_pos[s]
                    continue

            pos["mae_pct"] = max(float(pos["mae_pct"]), max(0.0, sdir * (ep - adv_px) / max(ep, 1e-12)) * 100.0)
            worst_floating += sdir * qty * (adv_px - ep)

        # 3. Exact hourly/bar funding settlement at close[i] (`-dir * fr * qty * close_px`!)
        funding_cf_bar = 0.0
        close_floating = 0.0
        long_notional = 0.0
        short_notional = 0.0
        for s, pos in open_pos.items():
            j = sym_to_col[s]
            px_c = float(close_mat[i, j])
            if not np.isfinite(px_c) or px_c <= 0:
                px_c = last_valid_px.get(s, float(pos["entry_px"]))
            else:
                last_valid_px[s] = px_c
            sdir = int(pos["dir"])
            qty = float(pos["qty"])
            cur_ntl = qty * px_c
            if sdir == 1:
                long_notional += cur_ntl
            else:
                short_notional += cur_ntl

            fr = float(fr_mat[i, j])
            if fr != 0.0 and np.isfinite(fr):
                f_cf = -sdir * fr * cur_ntl
                pos["funding_acc"] += f_cf
                realized_equity += f_cf
                funding_cf_bar += f_cf

            close_floating += sdir * qty * (px_c - float(pos["entry_px"]))

        mtm_eq = realized_equity + close_floating
        cur_day_last_mtm_eq = mtm_eq
        worst_eq = min(mtm_eq, post_rebal_realized_eq + worst_floating, realized_equity)
        worst_intraday_eq_trace.append(worst_eq)

        bar_mtm_rows.append(
            {
                "ts_ms": ts_ms,
                "mtm_equity": mtm_eq,
                "active_positions_count": len(open_pos),
                "gross_exposure_pct": ((long_notional + short_notional) / max(mtm_eq, 1e-9)) * 100.0,
                "cash_regime_on": len(open_pos) == 0,
            }
        )
        bar_accounting.append(
            {
                "ts_ms": ts_ms,
                "mtm_equity": round(mtm_eq, 10),
                "long_notional": round(long_notional, 10),
                "short_notional": round(short_notional, 10),
                "funding_cf_bar": round(funding_cf_bar, 10),
                "vol_scale": round(last_vol_scale, 6),
                "dd_throttled": bool(dd_throttled),
                "eff_risk_scale": round(last_eff_risk_scale, 6),
            }
        )
        daily_holdings[day_k] = {
            "active": len(open_pos) > 0,
            "longs": sorted(s for s, p in open_pos.items() if int(p["dir"]) == 1),
            "shorts": sorted(s for s, p in open_pos.items() if int(p["dir"]) == -1),
        }

    # Mark-to-close lingering positions on final bar so sim_trades totals reconcile
    final_i = eval_indices[-1]
    final_ts = int(ts_all[final_i])
    for s in sorted(list(open_pos.keys())):
        pos = open_pos.pop(s)
        j = sym_to_col[s]
        px_c = float(close_mat[final_i, j])
        if not np.isfinite(px_c) or px_c <= 0:
            px_c = last_valid_px.get(s, float(pos["entry_px"]))
        q = float(pos["qty"])
        # No artificial extra exit fee on end-of-window mark-to-market snapshot
        realized_equity += int(pos["dir"]) * q * (px_c - float(pos["entry_px"]))
        _record_closed_leg(s, pos, final_ts, px_c, q, 0.0, "end_of_window")
    realized_eq_trace.append(realized_equity)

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
        start_ts_ms=int(ts_all[eval_indices[0]]),
        end_ts_ms=int(ts_all[eval_indices[-1]]),
        benchmark_daily_rets=benchmark_daily_rets,
        rf_annual_pct=rf_annual_pct,
    )
    return {
        "sim_trades": sim_trades,
        "daily_mtm_df": daily_df,
        "bar_accounting": bar_accounting,
        "daily_holdings": daily_holdings,
        **summary,
    }
