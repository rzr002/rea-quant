"""Causal strategy replication kernels and shared declarative filter / accounting utilities."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import _tf_to_ms, infer_bar_interval_sec, resample_ohlcv_causal
from rea_quant.reverse.observability import (
    BASE_FEATURE_COLS,
    DERIVATIVE_FEATURE_COLS,
    build_causal_features,
    build_cross_sectional_rank_map,
    select_dev_benchmarks,
)

ALLOWED_FILTER_OPS = frozenset({">=", "<=", ">", "<"})
ALLOWED_FILTER_DIRECTIONS = frozenset({"BOTH", "LONG", "SHORT"})
CTA_LEDGER_TOURNAMENT_PRIMITIVES = (
    "donchian_breakout",
    "ema_trend_pullback",
    "mean_reversion_zscore",
    "ema_cross",
)
CTA_ENTRY_PRIMITIVES = (
    "donchian_breakout",
    "ema_trend_pullback",
    "mean_reversion_zscore",
    "ema_cross",
    "rsi_reversion",
    "rsi_momentum",
    "bollinger_breakout",
    "bollinger_reversion",
    "tsmom",
)
CTA_EXIT_PRIMITIVES = ("none", "ma_exit", "ema_cross_exit", "signal_flip", "donchian_exit")
CAUSAL_CASH_REGIME_RULES = (
    "bench_gt_sma20",
    "bench_gt_sma50",
    "bench_ret_7d_gt_0",
    "universe_breadth_gt_50pct",
)

EXTRA_KERNEL_FILTER_FEATURES = frozenset(
    {"rsi_2", "rsi_14", "adx_14", "dist_sma200_pct", "dist_ema200_pct", "bb_zscore_20"}
)

ALLOWED_KERNEL_PARAM_KEYS: dict[str, frozenset[str]] = {
    "asymmetric_cta": frozenset(
        {
            "atr_period",
            "atr_tp_mult",
            "bb_cross_back",
            "bb_ddof",
            "bb_period",
            "bb_std",
            "breakeven_ratchet_on_add1",
            "cash_regime_rule",
            "convex_profit_atr",
            "convex_trail_tighten_atr",
            "cooldown_bars",
            "directions",
            "donchian_bars",
            "enable_pyramiding",
            "entry_filters",
            "entry_lookback",
            "entry_primitive",
            "entry_primitive_audit",
            "exit_fast_span",
            "exit_lookback",
            "exit_ma_mode",
            "exit_ma_period",
            "exit_ma_type",
            "exit_primitive",
            "exit_slow_span",
            "fast_ema_span",
            "fixed_notional_pct",
            "fixed_tp_pct",
            "forbid_averaging_down",
            "init_sl_atr",
            "init_sl_pct",
            "max_adds",
            "max_concurrent_positions",
            "max_hold_bars",
            "max_position_notional_pct",
            "min_listing_age_days",
            "mode",
            "pullback_atr",
            "pyramid_size_scale",
            "pyramid_step_atr",
            "rebalance_every_bars",
            "regime_filter",
            "risk_budget_pct",
            "rsi_long_threshold",
            "rsi_mid",
            "rsi_period",
            "rsi_short_threshold",
            "rsi_signal_span",
            "sizing_mode",
            "slow_ema_span",
            "take_profit_pct",
            "target_ann_vol_pct",
            "tradable_symbols",
            "trail_arm_atr",
            "trail_dist_atr",
            "trend_ma_period",
            "trend_ma_type",
            "tsmom_lookback",
            "universe_symbols",
            "universe_top_n",
            "use_convex_trail",
            "vol_ewma",
            "vol_floor_ann_pct",
            "vol_lookback_bars",
            "z_entry",
        }
    ),
    "cross_sectional_rotational": frozenset(
        {
            "cash_regime_rule",
            "dd_throttle_pct",
            "dd_throttle_scale",
            "directions",
            "factor",
            "gross_leverage",
            "gross_long_target",
            "gross_short_target",
            "hysteresis_buffer",
            "keep_rank",
            "long_leg_mode",
            "max_abs_funding_8h_bps",
            "max_short_score",
            "min_history_bars",
            "min_history_days",
            "min_listing_age_days",
            "min_long_score",
            "mode",
            "per_leg_stop_pct",
            "price_stop_pct",
            "rebalance_hour_utc",
            "rebalance_interval_hours",
            "regime_filter",
            "short_funding_floor_3d_bps",
            "stop_loss_pct",
            "target_ann_vol_pct",
            "top_k_long",
            "top_k_short",
            "tradable_symbols",
            "universe_symbols",
            "universe_top_n",
            "vol_lookback_days",
            "vol_target_lookback_days",
            "weighting",
        }
    ),
    "passive_wick_ladder": frozenset(
        {
            "anchor_mode",
            "cash_regime_rule",
            "cooldown_after_stop_bars",
            "cooldown_bars",
            "directions",
            "entry_filters",
            "equity_stop_pct",
            "exit_order_type",
            "margin_per_rung_cap_pct_equity",
            "max_concurrent_positions",
            "max_hold_bars",
            "max_rungs",
            "min_listing_age_days",
            "mode",
            "near_offset_pct",
            "price_stop_pct",
            "regime_filter",
            "rung_notional_pct_equity",
            "rung_step_pct",
            "tp_pct",
            "tradable_symbols",
            "universe_symbols",
            "universe_top_n",
        }
    ),
    "pairs_spread": frozenset(
        {
            "beta_window",
            "cash_regime_rule",
            "cooldown_bars",
            "directions",
            "entry_filters",
            "gross_leverage",
            "hedge_mode",
            "leg_a",
            "leg_b",
            "max_hold_bars",
            "mode",
            "pair",
            "pair_mode",
            "pair_stop_pct",
            "regime_filter",
            "tradable_symbols",
            "universe_symbols",
            "z_entry",
            "z_entry_long",
            "z_entry_short",
            "z_exit",
            "z_stop",
            "z_window",
        }
    ),
    "funding_carry": frozenset(
        {
            "directions",
            "entry_ann_funding_pct",
            "exit_ann_funding_pct",
            "lookback_bars",
            "max_concurrent_positions",
            "max_positions",
            "min_hold_bars",
            "min_listing_age_days",
            "mode",
            "perp_notional_pct_equity",
            "spot_fee_bps",
            "tradable_symbols",
            "universe_symbols",
            "universe_top_n",
        }
    ),
}


def validate_kernel_params(kernel: str, params: dict[str, Any] | None) -> None:
    """Reject unknown or misspelled kernel_params keys against `ALLOWED_KERNEL_PARAM_KEYS`."""
    if not params:
        return
    if not isinstance(params, dict):
        raise ValueError(f"kernel_params[{kernel!r}] must be a dict, got {type(params).__name__}")
    allowed = ALLOWED_KERNEL_PARAM_KEYS.get(kernel)
    if allowed is None:
        return
    unknown = sorted(str(k) for k in params.keys() if str(k) not in allowed)
    if unknown:
        raise ValueError(
            f"Unknown or misspelled kernel_params key(s) for `{kernel}`: {unknown}. "
            f"Check spelling against ALLOWED_KERNEL_PARAM_KEYS[{kernel!r}]."
        )
STATIC_CAUSAL_FEATURES = (
    frozenset(BASE_FEATURE_COLS)
    | frozenset(DERIVATIVE_FEATURE_COLS)
    | frozenset({"xs_rank_ret_60"})
    | EXTRA_KERNEL_FILTER_FEATURES
)
_DYNAMIC_CAUSAL_FEATURE_RE = re.compile(
    r"^(?:htf_(?:5m|15m|30m|1h|4h|1d)_(?:ret_1|ret_5|ret_6|dist_ema20_atr|donchian20_pos|rv_20)"
    r"|bench[01]_(?:ret_24h|dist_ema20)"
    r"|rel_ret_vs_bench[01]_24h)$"
)


def is_whitelisted_causal_feature(name: str) -> bool:
    """Return True iff `name` is an audited causal feature column (never an arbitrary expression)."""
    if not isinstance(name, str) or not name:
        return False
    return (name in STATIC_CAUSAL_FEATURES) or bool(_DYNAMIC_CAUSAL_FEATURE_RE.match(name))


def validate_entry_filters(filters: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Validate declarative entry filters against strict causal whitelist & operator allow-list (ZERO eval())."""
    if not filters:
        return []
    if not isinstance(filters, list):
        raise ValueError("entry_filters must be a list of declarative filter dicts")
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(filters):
        if not isinstance(item, dict):
            raise ValueError(f"entry_filters[{idx}] must be a dict, got {type(item).__name__}")
        feat = item.get("feature")
        op = item.get("op")
        thr = item.get("threshold")
        direction = str(item.get("direction", "BOTH")).upper()
        if not is_whitelisted_causal_feature(str(feat or "")):
            raise ValueError(f"Unsafe or unknown causal feature in entry_filters[{idx}]: {feat!r}")
        if op not in ALLOWED_FILTER_OPS:
            raise ValueError(f"Unsupported filter operator in entry_filters[{idx}]: {op!r} (allowed: >=, <=, >, <)")
        if direction not in ALLOWED_FILTER_DIRECTIONS:
            raise ValueError(f"Unsupported filter direction in entry_filters[{idx}]: {direction!r}")
        if not isinstance(thr, (int, float, np.integer, np.floating)) or not math.isfinite(float(thr)):
            raise ValueError(f"Non-finite threshold in entry_filters[{idx}]: {thr!r}")
        validated.append(
            {
                "feature": str(feat),
                "op": str(op),
                "threshold": float(thr),
                "direction": direction,
            }
        )
    return validated


def prepare_kernel_causal_context(
    market_ohlcv: dict[str, pd.DataFrame],
    entry_filters: list[dict[str, Any]],
    since_ms: int | None = None,
    until_ms: int | None = None,
) -> tuple[list[tuple[str, pd.DataFrame]], dict[str, pd.Series], list[str]]:
    """Build strictly causal Dev-volume benchmark series, optional XS-rank map & required HTF names.

    Anti-lookahead invariant:
    - Truncates market bars strictly `< until_ms` before ranking benchmarks or computing XS ranks.
    - When `since_ms` is set and pre-`since_ms` warmup (`>= 30` bars) exists, ranks benchmark symbols
      strictly on pre-`since_ms` volume so OOS/virgin volumes are never peeked.
    - Zero hardcoded tickers (uses `select_dev_benchmarks(..., benchmarks_spec="auto")`).
    """
    mkt_trunc: dict[str, pd.DataFrame] = {}
    for sym, df in sorted(market_ohlcv.items()):
        if df is None or df.empty:
            continue
        sub = df[df["ts_ms"] < until_ms].reset_index(drop=True) if until_ms is not None else df
        if not sub.empty:
            sub.attrs.update(df.attrs)
            mkt_trunc[sym] = sub

    bench_pool = mkt_trunc
    if since_ms is not None:
        pre_since: dict[str, pd.DataFrame] = {}
        for sym, df in mkt_trunc.items():
            sub_pre = df[df["ts_ms"] < since_ms]
            if len(sub_pre) >= 30:
                sub_pre.attrs.update(df.attrs)
                pre_since[sym] = sub_pre
        if pre_since:
            bench_pool = pre_since

    bench_syms = select_dev_benchmarks(bench_pool, benchmarks_spec="auto", max_benchmarks=2)
    benchmark_dfs = [(bs, mkt_trunc[bs]) for bs in bench_syms if bs in mkt_trunc]

    req_htfs: list[str] = []
    need_xs = False
    for f in entry_filters:
        fname = str(f.get("feature") or "")
        if fname == "xs_rank_ret_60":
            need_xs = True
        m_htf = re.match(r"^htf_(5m|15m|30m|1h|4h|1d)_", fname)
        if m_htf and m_htf.group(1) not in req_htfs:
            req_htfs.append(m_htf.group(1))

    xs_rank_map = build_cross_sectional_rank_map(mkt_trunc, lookback_bars=60) if need_xs else {}
    return benchmark_dfs, xs_rank_map, req_htfs


def build_kernel_symbol_features(
    ordered_df: pd.DataFrame,
    sym: str,
    funding_df: pd.DataFrame | None,
    benchmark_dfs: list[tuple[str, pd.DataFrame]],
    xs_rank_map: dict[str, pd.Series],
    req_htfs: list[str],
    mtf_map: dict[str, dict[str, pd.DataFrame]] | None = None,
) -> pd.DataFrame:
    """Build strictly causal symbol features including benchmarks (`bench0_*`), optional HTF & XS rank."""
    mtf_for_sym: dict[str, pd.DataFrame] = {}
    src_bar_ms = max(1_000, int(round(infer_bar_interval_sec(ordered_df) * 1000.0)))
    for tf in req_htfs:
        hdf = (mtf_map or {}).get(tf, {}).get(sym)
        if hdf is None or hdf.empty:
            if _tf_to_ms(tf) > src_bar_ms:
                hdf = resample_ohlcv_causal(ordered_df, tf)
        if hdf is not None and len(hdf) >= 25:
            mtf_for_sym[tf] = hdf

    feats = build_causal_features(
        ordered_df,
        funding_df=funding_df,
        mtf_dfs=mtf_for_sym or None,
        benchmark_dfs=benchmark_dfs or None,
        symbol=sym,
    )
    if xs_rank_map:
        xs_ser = xs_rank_map.get(sym)
        feats["xs_rank_ret_60"] = feats["ts_ms"].map(xs_ser).to_numpy(dtype=float) if xs_ser is not None else np.nan

    # Strictly lagged (`shift(1)`) high-frequency spec filter features (never mutates Ledger BASE_FEATURE_COLS)
    h_s = ordered_df["high"].astype(float)
    l_s = ordered_df["low"].astype(float)
    c_s = ordered_df["close"].astype(float).clip(lower=1e-9)
    feats["rsi_2"] = compute_wilder_rsi(c_s, 2).shift(1).to_numpy(dtype=float)
    feats["rsi_14"] = compute_wilder_rsi(c_s, 14).shift(1).to_numpy(dtype=float)
    feats["adx_14"] = compute_wilder_adx(h_s, l_s, c_s, 14).shift(1).to_numpy(dtype=float)
    sma200 = c_s.rolling(200, min_periods=200).mean()
    ema200 = c_s.ewm(span=200, adjust=False, min_periods=200).mean()
    feats["dist_sma200_pct"] = ((c_s / sma200.clip(lower=1e-9) - 1.0) * 100.0).shift(1).to_numpy(dtype=float)
    feats["dist_ema200_pct"] = ((c_s / ema200.clip(lower=1e-9) - 1.0) * 100.0).shift(1).to_numpy(dtype=float)
    bb_m20 = c_s.rolling(20, min_periods=20).mean()
    bb_s20 = c_s.rolling(20, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    feats["bb_zscore_20"] = ((c_s - bb_m20) / bb_s20).shift(1).to_numpy(dtype=float)
    return feats


def eval_filter_mask(
    filters: list[dict[str, Any]],
    feats_df: pd.DataFrame,
    direction: str,
) -> np.ndarray:
    """Evaluate validated declarative entry filters on a causal feature DataFrame without eval()."""
    n = len(feats_df)
    mask = np.ones(n, dtype=bool)
    dir_u = direction.upper()
    for f in filters:
        f_dir = f["direction"]
        if f_dir != "BOTH" and f_dir != dir_u:
            continue
        col_name = f["feature"]
        if col_name not in feats_df.columns:
            return np.zeros(n, dtype=bool)
        vals = feats_df[col_name].to_numpy(dtype=float)
        thr = float(f["threshold"])
        op = f["op"]
        finite = np.isfinite(vals)
        if op == ">=":
            cond = finite & (vals >= thr)
        elif op == "<=":
            cond = finite & (vals <= thr)
        elif op == ">":
            cond = finite & (vals > thr)
        elif op == "<":
            cond = finite & (vals < thr)
        else:
            raise ValueError(f"Unsupported operator: {op!r}")
        mask &= cond
    return mask


def compute_wilder_rsi(close_s: pd.Series, period: int = 14) -> pd.Series:
    """Compute causal Wilder-smoothed RSI (alpha = 1/period) in [0, 100] with safe zero-loss handling."""
    if isinstance(period, bool) or int(period) < 2:
        raise ValueError(f"RSI period must be an integer >= 2, got {period!r}")
    p = int(period)
    delta = close_s.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean()
    avg_loss = loss.ewm(alpha=1.0 / p, adjust=False, min_periods=p).mean()
    g_arr = avg_gain.to_numpy(dtype=float)
    l_arr = avg_loss.to_numpy(dtype=float)
    rsi = np.full(len(close_s), np.nan, dtype=float)
    valid = np.isfinite(g_arr) & np.isfinite(l_arr)
    both_zero = valid & (g_arr <= 1e-12) & (l_arr <= 1e-12)
    loss_zero = valid & (l_arr <= 1e-12) & (~both_zero)
    normal = valid & (l_arr > 1e-12)
    rsi[both_zero] = 50.0
    rsi[loss_zero] = 100.0
    rs = np.divide(g_arr[normal], l_arr[normal])
    rsi[normal] = 100.0 - (100.0 / (1.0 + rs))
    return pd.Series(rsi, index=close_s.index, dtype=float)


def compute_wilder_adx(
    high_s: pd.Series,
    low_s: pd.Series,
    close_s: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Compute strictly causal Wilder-smoothed ADX in [0, 100] (call `.shift(1)` for decision-time causality)."""
    if isinstance(period, bool) or int(period) < 2:
        raise ValueError(f"ADX period must be an integer >= 2, got {period!r}")
    p = int(period)
    h = high_s.astype(float)
    l = low_s.astype(float)
    c = close_s.astype(float)
    up_move = h.diff()
    down_move = -l.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=close_s.index, dtype=float
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=close_s.index, dtype=float
    )
    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    alpha = 1.0 / p
    atr = tr.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
    p_dm_sm = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
    m_dm_sm = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=p).mean()
    atr_safe = atr.where(atr > 1e-12)
    plus_di = 100.0 * (p_dm_sm / atr_safe)
    minus_di = 100.0 * (m_dm_sm / atr_safe)
    di_sum = plus_di + minus_di
    dx = pd.Series(
        np.where(
            np.isfinite(di_sum) & (di_sum > 1e-12),
            100.0 * np.abs(plus_di - minus_di) / np.where(di_sum > 1e-12, di_sum, 1.0),
            np.where(np.isfinite(di_sum), 0.0, np.nan),
        ),
        index=close_s.index,
        dtype=float,
    )
    return dx.ewm(alpha=alpha, adjust=False, min_periods=p).mean()


def compute_required_warmup_bars(
    spec: dict[str, Any],
    kernel: str,
    bar_sec: float,
) -> int:
    """Deterministically derive minimum pre-roll warmup bars needed by indicators, filters, sizing & regime rules."""
    bsec = max(1.0, float(bar_sec))
    bars_per_day = max(1, int(round(86_400.0 / bsec)))
    kp_map = spec.get("kernel_params") if isinstance(spec, dict) else None
    if isinstance(kp_map, dict) and isinstance(kp_map.get(kernel), dict):
        kp = dict(kp_map[kernel])
    elif isinstance(spec, dict) and "kernel_params" not in spec:
        kp = dict(spec)
    else:
        kp = {}

    req = 0

    # 1. Kernel-specific lookbacks
    if kernel == "asymmetric_cta":
        atr_p = int(kp.get("atr_period", 14) or 14)
        req = max(req, atr_p + 2)
        prim = str(kp.get("entry_primitive", "donchian_breakout") or "donchian_breakout").strip().lower()
        elb = int(kp.get("entry_lookback", kp.get("donchian_bars", 20)) or 20)
        if prim == "donchian_breakout":
            req = max(req, elb + 2)
        elif prim == "ema_trend_pullback":
            req = max(req, max(50, elb) + 2)
        elif prim == "ema_cross":
            req = max(req, max(int(kp.get("slow_ema_span", 21) or 21), int(kp.get("fast_ema_span", 9) or 9)) + 2)
        elif prim == "rsi_reversion":
            req = max(req, int(kp.get("rsi_period", 2) or 2) + 2)
        elif prim == "rsi_momentum":
            req = max(req, int(kp.get("rsi_period", 14) or 14) + int(kp.get("rsi_signal_span", 0) or 0) + 2)
        elif prim in ("bollinger_breakout", "bollinger_reversion"):
            req = max(req, int(kp.get("bb_period", 20) or 20) + 2)
        elif prim == "tsmom":
            ts_lb = kp.get("tsmom_lookback")
            req = max(req, (int(ts_lb) if ts_lb is not None else elb) + 2)
        else:
            req = max(req, max(20, atr_p) + 2)

        tma = int(kp.get("trend_ma_period", 0) or 0)
        if tma > 0:
            req = max(req, tma + 2)

        ep = str(kp.get("exit_primitive", "none") or "none").strip().lower()
        if ep == "ma_exit":
            req = max(req, int(kp.get("exit_ma_period", 20) or 20) + 2)
        elif ep == "ema_cross_exit":
            req = max(req, int(kp.get("exit_slow_span", 50) or 50) + 2)
        elif ep == "donchian_exit":
            req = max(req, int(kp.get("exit_lookback", 10) or 10) + 2)

        if str(kp.get("sizing_mode", "inv_vol") or "inv_vol").strip().lower() == "vol_target":
            req = max(req, int(kp.get("vol_lookback_bars", 60) or 60) + 2)

    elif kernel == "cross_sectional_rotational":
        fac = str(kp.get("factor", "vol_adj_skip14_2") or "vol_adj_skip14_2").strip().lower()
        fac_days_map = {
            "ret_1d": 1,
            "ret_3d": 3,
            "funding_carry": 3,
            "ret_7d": 7,
            "funding_carry_7d": 7,
            "skip14_2": 14,
            "vol_adj_skip14_2": 14,
            "ret_14d": 14,
            "vol_adj_ret_14d": 14,
            "ret_20d": 20,
            "ret_30d": 30,
            "vol_adj_ret_30d": 30,
            "lowvol_mom_30d": 30,
            "liq_mom_carry_30d": 30,
        }
        req = max(req, fac_days_map.get(fac, 14) * bars_per_day + 2)
        llm = str(kp.get("long_leg_mode", "factor_rank") or "factor_rank").strip().lower()
        if llm == "liquidity_leader_trend_gated":
            req = max(req, 50 * bars_per_day + 2)
        elif llm == "liquidity_leader":
            req = max(req, 30 * bars_per_day + 2)
        has_hist_cfg = False
        if kp.get("min_history_bars") is not None:
            req = max(req, int(kp["min_history_bars"]) + 2)
            has_hist_cfg = True
        if kp.get("min_history_days") is not None:
            req = max(req, int(round(float(kp["min_history_days"]) * bars_per_day)) + 2)
            has_hist_cfg = True
        if kp.get("vol_lookback_days") is not None:
            req = max(req, int(round(float(kp["vol_lookback_days"]) * bars_per_day)) + 2)
            has_hist_cfg = True
        if not has_hist_cfg:
            req = max(req, 14 * bars_per_day + 2)

    elif kernel == "pairs_spread":
        pmode = str(kp.get("pair_mode", "market_neutral") or "market_neutral").strip().lower()
        hmode = str(kp.get("hedge_mode", "rolling_ols" if pmode == "market_neutral" else "ratio") or "rolling_ols").strip().lower()
        zw = int(kp.get("z_window", 21) or 21)
        if hmode == "rolling_ols":
            bw = int(kp.get("beta_window", 120) or 120)
            req = max(req, bw + zw + 2)
        else:
            req = max(req, zw + 2)

    elif kernel == "funding_carry":
        req = max(req, int(kp.get("lookback_bars", 24) or 24) + 2)

    elif kernel == "passive_wick_ladder":
        req = max(req, 2)

    # 2. Entry filters (shared across kernels)
    raw_filters = kp.get("entry_filters") if "entry_filters" in kp else (spec.get("entry_filters") if isinstance(spec, dict) else None)
    if isinstance(raw_filters, list):
        for item in raw_filters:
            if not isinstance(item, dict):
                continue
            fn = str(item.get("feature") or "").strip()
            if fn in ("dist_sma200_pct", "dist_ema200_pct"):
                req = max(req, 202)
            elif fn == "adx_14":
                req = max(req, 30)
            elif fn == "rsi_14":
                req = max(req, 16)
            elif fn == "rsi_2":
                req = max(req, 4)
            elif fn in ("xs_rank_ret_60", "ret_60"):
                req = max(req, 62)
            elif fn == "funding_z_24":
                req = max(req, 26)
            elif fn.startswith("htf_"):
                m_htf = re.match(r"^htf_(5m|15m|30m|1h|4h|1d)_", fn)
                if m_htf:
                    htf_ms = _tf_to_ms(m_htf.group(1))
                    req = max(req, int(math.ceil(20.0 * htf_ms / (bsec * 1000.0))) + 2)
            elif fn.startswith(("bench0_", "bench1_", "rel_ret_vs_bench")):
                req = max(req, max(20, bars_per_day) + 2)
            elif fn:
                req = max(req, 22)

    # 3. Cash regime rules (shared across kernels)
    reg_rule = kp.get("cash_regime_rule") or kp.get("regime_filter")
    if reg_rule is None and isinstance(spec, dict):
        reg_rule = spec.get("cash_regime_rule") or spec.get("regime_filter")
        for vk in ("hardened_spec", "faithful_spec"):
            vs = spec.get(vk)
            if reg_rule is None and isinstance(vs, dict):
                reg_rule = vs.get("cash_regime_rule") or vs.get("regime_filter")
    if reg_rule and str(reg_rule).strip().lower() != "none":
        rr = str(reg_rule).strip().lower()
        if rr == "bench_gt_sma50":
            req = max(req, 50 * bars_per_day + 2)
        elif rr in ("bench_gt_sma20", "universe_breadth_gt_50pct"):
            req = max(req, 20 * bars_per_day + 2)
        elif rr == "bench_ret_7d_gt_0":
            req = max(req, 7 * bars_per_day + 2)

    return int(max(0, req))


def _validate_int_param(val: Any, name: str, min_val: int) -> int:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer >= {min_val}, got {val!r}")
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {min_val}, got {val!r}") from exc
    if iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    return iv


def _validate_float_param(val: Any, name: str, min_val: float | None = None, max_val: float | None = None) -> float:
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {val!r}")
    return fv


def _compute_causal_trend_ma_gates(
    c_s: pd.Series,
    trend_ma_period: int,
    trend_ma_type: str = "sma",
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return strictly lagged (`shift(1)`) trend filter masks `(long_ok, short_ok, min_warmup)`."""
    n = len(c_s)
    p = _validate_int_param(trend_ma_period, "trend_ma_period", 0)
    if p == 0:
        ones = np.ones(n, dtype=bool)
        return ones, ones, 0
    mtype = str(trend_ma_type or "sma").strip().lower()
    if mtype not in ("sma", "ema"):
        raise ValueError(f"trend_ma_type must be 'sma' or 'ema', got {trend_ma_type!r}")
    if mtype == "sma":
        ma = c_s.rolling(p, min_periods=p).mean()
    else:
        ma = c_s.ewm(span=p, adjust=False, min_periods=p).mean()
    c_1 = c_s.shift(1)
    ma_1 = ma.shift(1)
    long_ok = (c_1 > ma_1).fillna(False).to_numpy(dtype=bool)
    short_ok = (c_1 < ma_1).fillna(False).to_numpy(dtype=bool)
    return long_ok, short_ok, p + 1


def compute_cta_primitive_signals(
    ordered: pd.DataFrame,
    entry_primitive: str = "donchian_breakout",
    entry_lookback: int = 20,
    atr_period: int = 14,
    pullback_atr: float = 0.75,
    z_entry: float = 1.5,
    fast_ema_span: int = 9,
    slow_ema_span: int = 21,
    rsi_period: int = 14,
    rsi_long_threshold: float | None = None,
    rsi_short_threshold: float | None = None,
    rsi_signal_span: int = 0,
    rsi_mid: float = 50.0,
    bb_period: int = 20,
    bb_std: float = 2.0,
    bb_ddof: int = 0,
    bb_cross_back: bool = False,
    trend_ma_period: int = 0,
    trend_ma_type: str = "sma",
    tsmom_lookback: int | None = None,
    rebalance_every_bars: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal (`<= t-1` completed bar) CTA entry primitive masks & ATR arrays.

    Supported primitives (all zero-lookahead, `shift(1)`/`shift(2)` ONLY):
    - `donchian_breakout`: `close[t-1]` breaks above/below prior `entry_lookback` completed-bar high/low.
    - `ema_trend_pullback`: `ema20[t-1] > ema50[t-1]` (LONG) / `<` (SHORT) + recent pullback within
      `pullback_atr * atr[t-1]` of `ema20` on `t-2` or `t-1` + directional candle confirmation on `t-1`.
    - `mean_reversion_zscore`: `dist_ema20_atr` reached `<= -z_entry` (LONG) / `>= +z_entry` (SHORT) on
      `t-2` or `t-1` with causal rollover confirmation on completed bar `t-1`.
    - `ema_cross`: strictly causal `ewm(adjust=False)` crossover on `shift(1)` vs `shift(2)` with
      `2 <= fast_ema_span < slow_ema_span` and `warmup_ok >= max(slow_ema_span + 2, atr_period + 2)`.
    - `rsi_reversion`: strictly causal Wilder RSI mean-reversion (`rsi[t-1] < rsi_long_threshold` for LONG,
      `> rsi_short_threshold` for SHORT) with optional `trend_ma_period` filter (`close[t-1] > MA[t-1]`).
    - `rsi_momentum`: strictly causal Wilder RSI momentum — either RSI crossing its EMA (`rsi_signal_span >= 2`)
      above/below `rsi_mid`, or threshold crossover (`rsi_signal_span == 0`), with optional trend MA filter.
    - `bollinger_breakout`: strictly causal `close[t-1] > upper[t-1]` (LONG) / `< lower[t-1]` (SHORT) with
      optional `trend_ma_period` filter.
    - `bollinger_reversion`: strictly causal `close[t-1] < lower[t-1]` (or cross-back above lower band when
      `bb_cross_back=True`) for LONG and symmetric upper band for SHORT, with optional trend MA filter.
    - `tsmom`: strictly causal time-series momentum `sign(close[t-1] / close[t-1-L] - 1)` on optional
      `rebalance_every_bars` cadence.
    """
    prim = str(entry_primitive or "donchian_breakout").strip().lower()
    if prim not in CTA_ENTRY_PRIMITIVES:
        raise ValueError(f"Unsupported asymmetric_cta entry_primitive: {entry_primitive!r} (allowed: {CTA_ENTRY_PRIMITIVES})")
    if isinstance(fast_ema_span, bool) or isinstance(slow_ema_span, bool):
        raise ValueError("fast_ema_span and slow_ema_span must be integers")
    fast_span = int(fast_ema_span)
    slow_span = int(slow_ema_span)
    if not (2 <= fast_span < slow_span):
        raise ValueError(
            f"ema_cross requires 2 <= fast_ema_span < slow_ema_span, got fast_ema_span={fast_ema_span!r}, slow_ema_span={slow_ema_span!r}"
        )

    o_s = ordered["open"].astype(float)
    h_s = ordered["high"].astype(float)
    l_s = ordered["low"].astype(float)
    c_s = ordered["close"].astype(float)
    n = len(ordered)

    tr = np.maximum(h_s - l_s, np.maximum((h_s - c_s.shift(1)).abs(), (l_s - c_s.shift(1)).abs()))
    atr_raw = tr.rolling(atr_period, min_periods=max(2, min(atr_period, 5))).mean()
    atr_lag = atr_raw.shift(1).to_numpy(dtype=float)

    if prim == "donchian_breakout":
        donch_hi_prev = h_s.shift(2).rolling(entry_lookback, min_periods=entry_lookback).max()
        donch_lo_prev = l_s.shift(2).rolling(entry_lookback, min_periods=entry_lookback).min()
        sig_long = (c_s.shift(1) > donch_hi_prev).fillna(False).to_numpy(dtype=bool)
        sig_short = (c_s.shift(1) < donch_lo_prev).fillna(False).to_numpy(dtype=bool)
    elif prim == "ema_trend_pullback":
        ema20 = c_s.ewm(span=20, adjust=False).mean()
        ema50 = c_s.ewm(span=50, adjust=False).mean()
        ema20_1, ema50_1 = ema20.shift(1), ema50.shift(1)
        ema20_2 = ema20.shift(2)
        atr_1 = atr_raw.shift(1).clip(lower=1e-9)
        atr_2 = atr_raw.shift(2).clip(lower=1e-9)
        o_1, h_1, l_1, c_1 = o_s.shift(1), h_s.shift(1), l_s.shift(1), c_s.shift(1)
        h_2, l_2 = h_s.shift(2), l_s.shift(2)
        warmup_ok = np.arange(n) >= max(20, entry_lookback)
        pull_l = (l_1 <= ema20_1 + pullback_atr * atr_1) | (l_2 <= ema20_2 + pullback_atr * atr_2)
        pull_s = (h_1 >= ema20_1 - pullback_atr * atr_1) | (h_2 >= ema20_2 - pullback_atr * atr_2)
        sig_long = (
            warmup_ok
            & ((ema20_1 > ema50_1) & pull_l & (c_1 > o_1) & (c_1 >= ema20_1 - pullback_atr * atr_1))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        sig_short = (
            warmup_ok
            & ((ema20_1 < ema50_1) & pull_s & (c_1 < o_1) & (c_1 <= ema20_1 + pullback_atr * atr_1))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    elif prim == "ema_cross":
        fast_ema = c_s.ewm(span=fast_span, adjust=False).mean()
        slow_ema = c_s.ewm(span=slow_span, adjust=False).mean()
        fast_s1, slow_s1 = fast_ema.shift(1), slow_ema.shift(1)
        fast_s2, slow_s2 = fast_ema.shift(2), slow_ema.shift(2)
        warmup_ok = np.arange(n) >= max(slow_span + 2, atr_period + 2)
        sig_long = (
            warmup_ok
            & ((fast_s1 > slow_s1) & (fast_s2 <= slow_s2))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        sig_short = (
            warmup_ok
            & ((fast_s1 < slow_s1) & (fast_s2 >= slow_s2))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    elif prim == "rsi_reversion":
        rp = _validate_int_param(rsi_period, "rsi_period", 2)
        l_thr = _validate_float_param(5.0 if rsi_long_threshold is None else rsi_long_threshold, "rsi_long_threshold", 0.0, 100.0)
        s_thr = _validate_float_param(95.0 if rsi_short_threshold is None else rsi_short_threshold, "rsi_short_threshold", 0.0, 100.0)
        trend_l, trend_s, ma_warm = _compute_causal_trend_ma_gates(c_s, trend_ma_period, trend_ma_type)
        rsi_1 = compute_wilder_rsi(c_s, rp).shift(1)
        warmup_ok = np.arange(n) >= max(rp + 2, atr_period + 2, ma_warm)
        sig_long = warmup_ok & trend_l & (rsi_1 < l_thr).fillna(False).to_numpy(dtype=bool)
        sig_short = warmup_ok & trend_s & (rsi_1 > s_thr).fillna(False).to_numpy(dtype=bool)
    elif prim == "rsi_momentum":
        rp = _validate_int_param(rsi_period, "rsi_period", 2)
        sig_span = _validate_int_param(rsi_signal_span, "rsi_signal_span", 0)
        if sig_span == 1:
            raise ValueError("rsi_signal_span must be 0 (threshold mode) or >= 2 (RSI-EMA crossover mode)")
        mid_v = _validate_float_param(rsi_mid, "rsi_mid", 0.0, 100.0)
        trend_l, trend_s, ma_warm = _compute_causal_trend_ma_gates(c_s, trend_ma_period, trend_ma_type)
        rsi = compute_wilder_rsi(c_s, rp)
        rsi_1, rsi_2 = rsi.shift(1), rsi.shift(2)
        if sig_span >= 2:
            r_ema = rsi.ewm(span=sig_span, adjust=False, min_periods=sig_span).mean()
            rema_1, rema_2 = r_ema.shift(1), r_ema.shift(2)
            warmup_ok = np.arange(n) >= max(rp + sig_span + 2, atr_period + 2, ma_warm)
            sig_long = (
                warmup_ok
                & trend_l
                & ((rsi_1 > rema_1) & (rsi_2 <= rema_2) & (rema_1 > mid_v)).fillna(False).to_numpy(dtype=bool)
            )
            sig_short = (
                warmup_ok
                & trend_s
                & ((rsi_1 < rema_1) & (rsi_2 >= rema_2) & (rema_1 < mid_v)).fillna(False).to_numpy(dtype=bool)
            )
        else:
            l_thr = _validate_float_param(mid_v if rsi_long_threshold is None else rsi_long_threshold, "rsi_long_threshold", 0.0, 100.0)
            s_thr = _validate_float_param(mid_v if rsi_short_threshold is None else rsi_short_threshold, "rsi_short_threshold", 0.0, 100.0)
            warmup_ok = np.arange(n) >= max(rp + 2, atr_period + 2, ma_warm)
            sig_long = warmup_ok & trend_l & ((rsi_1 > l_thr) & (rsi_2 <= l_thr)).fillna(False).to_numpy(dtype=bool)
            sig_short = warmup_ok & trend_s & ((rsi_1 < s_thr) & (rsi_2 >= s_thr)).fillna(False).to_numpy(dtype=bool)
    elif prim in ("bollinger_breakout", "bollinger_reversion"):
        bp = _validate_int_param(bb_period, "bb_period", 2)
        bstd = _validate_float_param(bb_std, "bb_std", 1e-6)
        bddof = _validate_int_param(bb_ddof, "bb_ddof", 0)
        if bddof not in (0, 1):
            raise ValueError(f"bb_ddof must be 0 or 1, got {bb_ddof!r}")
        trend_l, trend_s, ma_warm = _compute_causal_trend_ma_gates(c_s, trend_ma_period, trend_ma_type)
        mid = c_s.rolling(bp, min_periods=bp).mean()
        sd = c_s.rolling(bp, min_periods=bp).std(ddof=bddof)
        upper = mid + bstd * sd
        lower = mid - bstd * sd
        c_1, c_2 = c_s.shift(1), c_s.shift(2)
        up_1, up_2 = upper.shift(1), upper.shift(2)
        lo_1, lo_2 = lower.shift(1), lower.shift(2)
        warmup_ok = np.arange(n) >= max(bp + 2, atr_period + 2, ma_warm)
        if prim == "bollinger_breakout":
            sig_long = warmup_ok & trend_l & (c_1 > up_1).fillna(False).to_numpy(dtype=bool)
            sig_short = warmup_ok & trend_s & (c_1 < lo_1).fillna(False).to_numpy(dtype=bool)
        elif bool(bb_cross_back):
            sig_long = warmup_ok & trend_l & ((c_1 > lo_1) & (c_2 <= lo_2)).fillna(False).to_numpy(dtype=bool)
            sig_short = warmup_ok & trend_s & ((c_1 < up_1) & (c_2 >= up_2)).fillna(False).to_numpy(dtype=bool)
        else:
            sig_long = warmup_ok & trend_l & (c_1 < lo_1).fillna(False).to_numpy(dtype=bool)
            sig_short = warmup_ok & trend_s & (c_1 > up_1).fillna(False).to_numpy(dtype=bool)
    elif prim == "tsmom":
        lb = _validate_int_param(entry_lookback if tsmom_lookback is None else tsmom_lookback, "tsmom_lookback", 2)
        rebal_n = _validate_int_param(rebalance_every_bars, "rebalance_every_bars", 1)
        ret_l_1 = (c_s / c_s.shift(lb).clip(lower=1e-9) - 1.0).shift(1)
        warm_idx = max(lb + 2, atr_period + 2)
        idx_arr = np.arange(n)
        warmup_ok = idx_arr >= warm_idx
        if rebal_n > 1:
            bar_ms = max(1_000, int(round(infer_bar_interval_sec(ordered) * 1000.0)))
            utc_slot = ordered["ts_ms"].to_numpy(dtype=np.int64) // bar_ms
            cadence = warmup_ok & ((utc_slot % rebal_n) == 0)
        else:
            cadence = warmup_ok
        sig_long = cadence & (ret_l_1 > 0.0).fillna(False).to_numpy(dtype=bool)
        sig_short = cadence & (ret_l_1 < 0.0).fillna(False).to_numpy(dtype=bool)
    else:  # mean_reversion_zscore
        ema20 = c_s.ewm(span=20, adjust=False).mean()
        dist_atr = (c_s - ema20) / atr_raw.clip(lower=1e-9)
        dist_1, dist_2 = dist_atr.shift(1), dist_atr.shift(2)
        o_1, c_1, c_2 = o_s.shift(1), c_s.shift(1), c_s.shift(2)
        warmup_ok = np.arange(n) >= max(15, atr_period + 2)
        sig_long = (
            warmup_ok
            & (((dist_1 <= -z_entry) | (dist_2 <= -z_entry)) & (dist_1 <= -0.5 * z_entry) & ((c_1 > o_1) | (c_1 > c_2)))
            .fillna(False)
            .to_numpy(dtype=bool)
        )
        sig_short = (
            warmup_ok
            & (((dist_1 >= z_entry) | (dist_2 >= z_entry)) & (dist_1 >= 0.5 * z_entry) & ((c_1 < o_1) | (c_1 < c_2)))
            .fillna(False)
            .to_numpy(dtype=bool)
        )

    return sig_long, sig_short, atr_lag, atr_raw.to_numpy(dtype=float)


def compute_cta_exit_signals(
    ordered: pd.DataFrame,
    exit_primitive: str = "none",
    exit_ma_period: int = 20,
    exit_ma_type: str = "sma",
    exit_ma_mode: str = "trend",
    exit_fast_span: int = 20,
    exit_slow_span: int = 50,
    exit_lookback: int = 10,
    entry_primitive: str = "donchian_breakout",
    raw_sig_long: np.ndarray | None = None,
    raw_sig_short: np.ndarray | None = None,
    tsmom_lookback: int = 20,
    atr_period: int = 14,
    rebalance_every_bars: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal (`<= t-1` completed bar) CTA signal-exit masks executed at `open[t]`."""
    n = len(ordered)
    ep = str(exit_primitive or "none").strip().lower()
    if ep not in CTA_EXIT_PRIMITIVES:
        raise ValueError(f"Unsupported asymmetric_cta exit_primitive: {exit_primitive!r} (allowed: {CTA_EXIT_PRIMITIVES})")
    if ep == "none":
        zeros = np.zeros(n, dtype=bool)
        return zeros, zeros

    c_s = ordered["close"].astype(float)
    c_1 = c_s.shift(1)

    if ep == "donchian_exit":
        ex_lb = _validate_int_param(exit_lookback, "exit_lookback", 2)
        h_s = ordered["high"].astype(float)
        l_s = ordered["low"].astype(float)
        donch_lo_prev = l_s.shift(2).rolling(ex_lb, min_periods=ex_lb).min()
        donch_hi_prev = h_s.shift(2).rolling(ex_lb, min_periods=ex_lb).max()
        exit_long = (c_1 < donch_lo_prev).fillna(False).to_numpy(dtype=bool)
        exit_short = (c_1 > donch_hi_prev).fillna(False).to_numpy(dtype=bool)
        return exit_long, exit_short

    if ep == "ma_exit":
        mp = _validate_int_param(exit_ma_period, "exit_ma_period", 2)
        mtype = str(exit_ma_type or "sma").strip().lower()
        if mtype not in ("sma", "ema"):
            raise ValueError(f"exit_ma_type must be 'sma' or 'ema', got {exit_ma_type!r}")
        mmode = str(exit_ma_mode or "trend").strip().lower()
        if mmode not in ("trend", "reversion"):
            raise ValueError(f"exit_ma_mode must be 'trend' or 'reversion', got {exit_ma_mode!r}")
        ma = c_s.rolling(mp, min_periods=mp).mean() if mtype == "sma" else c_s.ewm(span=mp, adjust=False, min_periods=mp).mean()
        ma_1 = ma.shift(1)
        if mmode == "trend":
            exit_long = (c_1 < ma_1).fillna(False).to_numpy(dtype=bool)
            exit_short = (c_1 > ma_1).fillna(False).to_numpy(dtype=bool)
        else:
            exit_long = (c_1 > ma_1).fillna(False).to_numpy(dtype=bool)
            exit_short = (c_1 < ma_1).fillna(False).to_numpy(dtype=bool)
        return exit_long, exit_short

    if ep == "ema_cross_exit":
        f_sp = _validate_int_param(exit_fast_span, "exit_fast_span", 2)
        s_sp = _validate_int_param(exit_slow_span, "exit_slow_span", 3)
        if f_sp >= s_sp:
            raise ValueError(f"ema_cross_exit requires 2 <= exit_fast_span < exit_slow_span, got {f_sp}, {s_sp}")
        f_ema = c_s.ewm(span=f_sp, adjust=False, min_periods=f_sp).mean().shift(1)
        s_ema = c_s.ewm(span=s_sp, adjust=False, min_periods=s_sp).mean().shift(1)
        exit_long = (f_ema < s_ema).fillna(False).to_numpy(dtype=bool)
        exit_short = (f_ema > s_ema).fillna(False).to_numpy(dtype=bool)
        return exit_long, exit_short

    # signal_flip
    if str(entry_primitive or "").strip().lower() == "tsmom":
        lb = _validate_int_param(tsmom_lookback, "tsmom_lookback", 2)
        rebal_n = _validate_int_param(rebalance_every_bars, "rebalance_every_bars", 1)
        ret_l_1 = (c_s / c_s.shift(lb).clip(lower=1e-9) - 1.0).shift(1)
        warm_idx = max(lb + 2, atr_period + 2)
        idx_arr = np.arange(n)
        if rebal_n > 1:
            bar_ms = max(1_000, int(round(infer_bar_interval_sec(ordered) * 1000.0)))
            utc_slot = ordered["ts_ms"].to_numpy(dtype=np.int64) // bar_ms
            cadence = (idx_arr >= warm_idx) & ((utc_slot % rebal_n) == 0)
        else:
            cadence = idx_arr >= warm_idx
        exit_long = cadence & (ret_l_1 <= 0.0).fillna(False).to_numpy(dtype=bool)
        exit_short = cadence & (ret_l_1 >= 0.0).fillna(False).to_numpy(dtype=bool)
        return exit_long, exit_short

    exit_long = np.asarray(raw_sig_short, dtype=bool) if raw_sig_short is not None else np.zeros(n, dtype=bool)
    exit_short = np.asarray(raw_sig_long, dtype=bool) if raw_sig_long is not None else np.zeros(n, dtype=bool)
    return exit_long, exit_short


def compute_causal_cash_regime_map(
    market_ohlcv: dict[str, pd.DataFrame],
    cash_rule: str | None,
    until_ms: int | None = None,
) -> dict[int, bool]:
    """Compute strictly causal risk-on boolean map `{ts_ms: bool}` across market bars.

    Anti-splicing & zero-lookahead invariants (`VETO-03`):
    - Truncates bars strictly `< until_ms` before building close/quote-volume panels.
    - Lags BOTH close and quote-volume by `shift(1)` before rolling indicators & volume-leader choice.
    - Computes per-symbol boolean regime matrices FIRST, then selects `[arange(n), bench_idx]` so
      raw prices from different symbols are NEVER spliced into one synthetic SMA/return series!
    """
    if not cash_rule or str(cash_rule).strip().lower() == "none":
        return {}
    rule = str(cash_rule).strip().lower()
    if rule not in CAUSAL_CASH_REGIME_RULES:
        raise ValueError(f"Unsupported cash_regime_rule: {cash_rule!r} (allowed: {CAUSAL_CASH_REGIME_RULES})")

    c_cols: dict[str, pd.Series] = {}
    qv_cols: dict[str, pd.Series] = {}
    bar_secs: list[float] = []
    for sym, df in sorted(market_ohlcv.items()):
        if df is None or df.empty or df.attrs.get("series_type") == "probability_curve":
            continue
        sub = df[df["ts_ms"] < until_ms] if until_ms is not None else df
        if sub.empty:
            continue
        ord_df = sub.sort_values("ts_ms").drop_duplicates("ts_ms")
        bar_secs.append(infer_bar_interval_sec(ord_df))
        idx = ord_df["ts_ms"].to_numpy(dtype=np.int64)
        c_arr = pd.to_numeric(ord_df["close"], errors="coerce").to_numpy(dtype=float)
        if "quote_volume" in ord_df.columns and ord_df["quote_volume"].notna().any():
            qv_arr = pd.to_numeric(ord_df["quote_volume"], errors="coerce").to_numpy(dtype=float)
        else:
            qv_arr = pd.to_numeric(ord_df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float) * np.maximum(c_arr, 0.0)
        c_cols[sym] = pd.Series(c_arr, index=idx)
        qv_cols[sym] = pd.Series(qv_arr, index=idx)

    if not c_cols:
        return {}

    close_df = pd.DataFrame(c_cols).sort_index()
    qv_df = pd.DataFrame(qv_cols).sort_index()
    n = len(close_df)
    if n == 0:
        return {}

    modal_bar_sec = float(Counter(int(round(x)) for x in bar_secs).most_common(1)[0][0]) if bar_secs else 3600.0
    bars_per_day = max(1, int(round(86_400.0 / max(modal_bar_sec, 1.0))))

    c_lag = close_df.shift(1)
    if rule == "universe_breadth_gt_50pct":
        sma20 = c_lag.rolling(max(2, 20 * bars_per_day), min_periods=max(2, 5 * bars_per_day)).mean()
        above = (c_lag > sma20).astype(float).where(sma20.notna() & c_lag.notna())
        breadth = above.mean(axis=1).fillna(1.0)
        mask = (breadth >= 0.50).to_numpy(dtype=bool)
    else:
        roll_qv = qv_df.shift(1).rolling(max(1, 14 * bars_per_day), min_periods=1).mean().fillna(-1.0)
        bench_idx = np.argmax(roll_qv.to_numpy(dtype=float), axis=1)
        if rule == "bench_gt_sma20":
            sma = c_lag.rolling(max(2, 20 * bars_per_day), min_periods=max(2, 5 * bars_per_day)).mean()
            valid = sma.notna().to_numpy() & c_lag.notna().to_numpy()
            sig_mat = np.where(valid, (c_lag > sma).to_numpy(dtype=bool), True)
            mask = sig_mat[np.arange(n), bench_idx]
        elif rule == "bench_gt_sma50":
            sma = c_lag.rolling(max(2, 50 * bars_per_day), min_periods=max(2, 10 * bars_per_day)).mean()
            valid = sma.notna().to_numpy() & c_lag.notna().to_numpy()
            sig_mat = np.where(valid, (c_lag > sma).to_numpy(dtype=bool), True)
            mask = sig_mat[np.arange(n), bench_idx]
        else:  # bench_ret_7d_gt_0
            b7 = max(1, 7 * bars_per_day)
            ret7 = c_lag / c_lag.shift(b7).clip(lower=1e-9) - 1.0
            sig_mat = np.where(ret7.notna().to_numpy(), (ret7 > 0.0).to_numpy(dtype=bool), True)
            mask = sig_mat[np.arange(n), bench_idx]

    return {int(ts): bool(val) for ts, val in zip(close_df.index.to_numpy(dtype=np.int64), mask)}


def compute_causal_bar_qv_24h_lag(ordered: pd.DataFrame, bar_sec: float) -> np.ndarray:
    """Compute strictly lagged rolling 24h dollar volume per bar via `.rolling(bars_24h, min_periods=1).sum().shift(1)`.

    Anti-lookahead invariant (`RFC-CTA-RANK-UNIVERSE-05`):
    - Bar `t` depends strictly on completed bars `<= t - 1` (never bar `t`'s volume or close!).
    """
    n = len(ordered)
    if n == 0:
        return np.array([], dtype=float)
    bars_24h = max(1, int(round(86_400.0 / max(float(bar_sec), 1.0))))
    if "quote_volume" in ordered.columns and ordered["quote_volume"].notna().any():
        qv_s = pd.to_numeric(ordered["quote_volume"], errors="coerce").fillna(0.0)
    else:
        vol_s = pd.to_numeric(ordered["volume"], errors="coerce").fillna(0.0) if "volume" in ordered.columns else pd.Series(0.0, index=ordered.index)
        close_s = pd.to_numeric(ordered["close"], errors="coerce").fillna(0.0)
        qv_s = vol_s * close_s
    return qv_s.rolling(bars_24h, min_periods=1).sum().shift(1).fillna(0.0).to_numpy(dtype=float)


def resolve_causal_bar_universe(
    bar_sym_indices: list[tuple[str, int]],
    sym_data: dict[str, dict[str, Any]],
    ts_ms: int,
    universe_top_n: int | None = None,
    min_listing_age_days: float = 0.0,
) -> set[str] | None:
    """Resolve strictly causal age-filtered Top-N liquid symbol set at bar `ts_ms` (`RFC-CTA-RANK-UNIVERSE-05`).

    - Computes listing age strictly from each symbol's first observed bar `first_ts_ms <= ts_ms` (zero ex-post peeking).
    - Masks listing-age eligibility BEFORE computing Top-N by lagged 24h dollar volume `(-qv_24h_lag[t], sym)`.
    - Returns `None` (no restriction) when `universe_top_n is None` and `min_listing_age_days <= 0`.
    """
    min_age_ms = max(0, int(round(float(min_listing_age_days or 0.0) * 86_400_000.0)))
    use_top_n = (universe_top_n is not None) and (int(universe_top_n) > 0)
    if min_age_ms <= 0 and not use_top_n:
        return None
    age_ok: list[tuple[float, str]] = []
    for sym, idx in bar_sym_indices:
        sd = sym_data[sym]
        first_ts = int(sd["first_ts_ms"])
        if (ts_ms - first_ts) < min_age_ms:
            continue
        qv_lag = float(sd["qv_24h_lag"][idx])
        if not np.isfinite(qv_lag):
            qv_lag = 0.0
        age_ok.append((-qv_lag, sym))
    if use_top_n:
        age_ok.sort(key=lambda item: (item[0], item[1]))
        return {sym for _, sym in age_ok[: int(universe_top_n)]}
    return {sym for _, sym in age_ok}


def utc_day_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def build_daily_mtm_dataframe(
    bar_mtm_rows: list[dict[str, Any]],
    realized_daily_pnl_map: dict[str, float],
    initial_equity: float,
    benchmark_daily_rets: pd.Series | None = None,
    warmup_end_ts_ms: int | None = None,
) -> pd.DataFrame:
    """Aggregate bar-level EOD MTM snapshots into canonical `daily_mtm_equity.csv` DataFrame."""
    cols = [
        "date_utc",
        "mtm_equity",
        "daily_mtm_ret",
        "daily_mtm_pnl",
        "realized_daily_pnl",
        "active_positions_count",
        "gross_exposure_pct",
        "cash_regime_on",
        "is_warmup",
        "btc_benchmark_daily_ret",
    ]
    if not bar_mtm_rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(bar_mtm_rows)
    df["date_utc"] = [utc_day_str(int(t)) for t in df["ts_ms"]]
    daily = (
        df.sort_values("ts_ms")
        .groupby("date_utc", sort=True)
        .agg(
            mtm_equity=("mtm_equity", "last"),
            active_positions_count=("active_positions_count", "max"),
            gross_exposure_pct=("gross_exposure_pct", "last"),
            cash_regime_on=("cash_regime_on", "last"),
            _last_ts_ms=("ts_ms", "max"),
        )
        .reset_index()
    )
    prev_eq = daily["mtm_equity"].shift(1).fillna(float(initial_equity))
    daily["daily_mtm_pnl"] = daily["mtm_equity"] - prev_eq
    daily["daily_mtm_ret"] = daily["daily_mtm_pnl"] / prev_eq.replace(0.0, np.nan)
    daily["daily_mtm_ret"] = daily["daily_mtm_ret"].fillna(0.0)
    daily["realized_daily_pnl"] = [float(realized_daily_pnl_map.get(d, 0.0)) for d in daily["date_utc"]]
    daily["mtm_equity"] = daily["mtm_equity"].round(6)
    daily["daily_mtm_ret"] = daily["daily_mtm_ret"].round(8)
    daily["daily_mtm_pnl"] = daily["daily_mtm_pnl"].round(6)
    daily["realized_daily_pnl"] = daily["realized_daily_pnl"].round(6)
    daily["gross_exposure_pct"] = daily["gross_exposure_pct"].round(4)
    daily["cash_regime_on"] = daily["cash_regime_on"].astype(bool)
    if warmup_end_ts_ms is not None:
        daily["is_warmup"] = (daily["_last_ts_ms"].astype("int64") < int(warmup_end_ts_ms)).astype(bool)
    else:
        daily["is_warmup"] = False
    if benchmark_daily_rets is not None and not benchmark_daily_rets.empty:
        bm_map = benchmark_daily_rets.to_dict()
        daily["btc_benchmark_daily_ret"] = [
            round(float(bm_map[d]), 8) if (d in bm_map and np.isfinite(float(bm_map[d]))) else np.nan
            for d in daily["date_utc"]
        ]
    else:
        daily["btc_benchmark_daily_ret"] = np.nan
    return daily[cols]


def compute_max_drawdown_pct(equity_series: list[float] | np.ndarray) -> float:
    arr = np.asarray(equity_series, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    roll_max = np.maximum.accumulate(arr)
    dd = np.where(roll_max > 1e-12, (arr - roll_max) / roll_max, 0.0)
    return float(np.min(dd) * 100.0)


def compute_quarterly_stability(
    daily_df: pd.DataFrame,
    benchmark_daily_rets: pd.Series | None = None,
    min_quarter_days: int = 45,
) -> list[dict[str, Any]]:
    """Compute per-quarter ROI, annualized Sharpe, MDD, and optional benchmark beta (strictly >=45 valid non-warmup days)."""
    if daily_df is None or daily_df.empty:
        return []
    work = daily_df.copy()
    if "is_warmup" in work.columns:
        work = work[~work["is_warmup"].astype(bool)].copy()
    if work.empty:
        return []
    dt = pd.to_datetime(work["date_utc"], utc=True)
    work["quarter"] = dt.dt.year.astype(str) + "Q" + dt.dt.quarter.astype(str)

    out: list[dict[str, Any]] = []
    for q_label, grp in work.groupby("quarter", sort=True):
        rets = grp["daily_mtm_ret"].to_numpy(dtype=float)
        eqs = grp["mtm_equity"].to_numpy(dtype=float)
        if len(rets) < max(1, int(min_quarter_days)):
            continue
        roi_pct = float((np.prod(1.0 + rets) - 1.0) * 100.0)
        sd = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
        sharpe = float(np.mean(rets) / sd * math.sqrt(365.0)) if sd > 1e-12 else 0.0
        mdd = compute_max_drawdown_pct(eqs)
        beta_b: float | None = None
        if benchmark_daily_rets is not None and not benchmark_daily_rets.empty:
            s_ser = pd.Series(rets, index=grp["date_utc"].to_list())
            joined = pd.concat([s_ser.rename("s"), benchmark_daily_rets.rename("b")], axis=1, sort=True).dropna()
            if len(joined) >= 5 and float(joined["b"].var(ddof=1)) > 1e-12:
                cov = float(np.cov(joined["s"], joined["b"], ddof=1)[0, 1])
                beta_b = round(cov / float(joined["b"].var(ddof=1)), 4)
        out.append(
            {
                "quarter": str(q_label),
                "days": int(len(rets)),
                "roi_pct": round(roi_pct, 3),
                "sharpe_ann": round(sharpe, 3),
                "mdd_pct": round(mdd, 3),
                "beta_bench": beta_b,
            }
        )
    return out


def summarize_kernel_result(
    sim_trades: list[dict[str, Any]],
    daily_df: pd.DataFrame,
    initial_equity: float,
    realized_equity_trace: list[float],
    worst_intraday_equity_trace: list[float],
    total_turnover_usd: float,
    start_ts_ms: int,
    end_ts_ms: int,
    benchmark_daily_rets: pd.Series | None = None,
    extra_warnings: list[str] | None = None,
    rf_annual_pct: float = 4.0,
    min_quarter_days: int = 45,
) -> dict[str, Any]:
    """Compute canonical headline metrics (Rf-excess, log Sharpe, Calmar, warmup-isolated), quarterly stability & warnings."""
    warnings = list(extra_warnings or [])

    if daily_df is not None and not daily_df.empty and "is_warmup" in daily_df.columns:
        warm_mask = daily_df["is_warmup"].astype(bool)
        eff_df = daily_df[~warm_mask].reset_index(drop=True)
        warm_df = daily_df[warm_mask]
        start_eq_eff = float(warm_df["mtm_equity"].iloc[-1]) if not warm_df.empty else float(initial_equity)
    else:
        eff_df = daily_df if (daily_df is not None) else pd.DataFrame()
        start_eq_eff = float(initial_equity)

    final_eq = float(daily_df["mtm_equity"].iloc[-1]) if (daily_df is not None and not daily_df.empty) else float(initial_equity)
    roi_pct = (final_eq / max(initial_equity, 1e-12) - 1.0) * 100.0

    rets = eff_df["daily_mtm_ret"].to_numpy(dtype=float) if not eff_df.empty else np.array([], dtype=float)
    eff_days = int(len(eff_df))
    sd = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
    sharpe_ann = float(np.mean(rets) / sd * math.sqrt(365.0)) if (len(rets) >= 2 and sd > 1e-12) else 0.0
    ann_vol_pct = float(sd * math.sqrt(365.0) * 100.0) if (len(rets) >= 2 and np.isfinite(sd)) else 0.0

    rf_ann = float(rf_annual_pct)
    rf_daily = ((1.0 + rf_ann / 100.0) ** (1.0 / 365.0) - 1.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0
    log_rf_daily = (math.log(max(1.0 + rf_ann / 100.0, 1e-9)) / 365.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0

    if len(rets) >= 2:
        ex_rets = rets - rf_daily
        sd_ex = float(np.std(ex_rets, ddof=1))
        sharpe_excess_ann = float(np.mean(ex_rets) / sd_ex * math.sqrt(365.0)) if sd_ex > 1e-12 else 0.0
        log_rets = np.log(np.maximum(1.0 + rets, 1e-9))
        log_ex = log_rets - log_rf_daily
        sd_log = float(np.std(log_ex, ddof=1))
        sharpe_log_excess_ann = float(np.mean(log_ex) / sd_log * math.sqrt(365.0)) if sd_log > 1e-12 else 0.0
    else:
        sharpe_excess_ann = 0.0
        sharpe_log_excess_ann = 0.0

    if eff_days >= 1:
        eff_final_eq = float(eff_df["mtm_equity"].iloc[-1])
        eff_roi_dec = (eff_final_eq / max(start_eq_eff, 1e-12)) - 1.0
        if (1.0 + eff_roi_dec) > 1e-12:
            log_cagr = math.log(1.0 + eff_roi_dec) * (365.0 / float(eff_days))
            cagr_pct = float(math.expm1(min(20.0, max(-20.0, log_cagr))) * 100.0)
        else:
            cagr_pct = -100.0
        excess_cagr_pct = cagr_pct - rf_ann
    else:
        cagr_pct = 0.0
        excess_cagr_pct = 0.0

    # Detect arithmetic vs geometric Sharpe inversion (e.g. losing money geometrically yet positive arithmetic Sharpe!)
    if (roi_pct < 0.0 and (sharpe_ann > 0.0 or sharpe_excess_ann > 0.0)) or (
        sharpe_excess_ann > 0.10 and sharpe_log_excess_ann < -0.05
    ):
        if "ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE" not in warnings:
            warnings.append("ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE")

    realized_mdd = compute_max_drawdown_pct(realized_equity_trace)
    mtm_mdd = compute_max_drawdown_pct(daily_df["mtm_equity"].to_numpy(dtype=float)) if (daily_df is not None and not daily_df.empty) else 0.0
    raw_intraday_mdd = compute_max_drawdown_pct(worst_intraday_equity_trace)
    # Peak intraday MDD is always <= min(realized_mdd, mtm_mdd) (both are <= 0)
    peak_intraday_mdd = min(raw_intraday_mdd, realized_mdd, mtm_mdd)

    if not eff_df.empty:
        act_mask = (eff_df["active_positions_count"].to_numpy(dtype=float) > 0.0) | (
            eff_df["gross_exposure_pct"].to_numpy(dtype=float) > 1e-9
        )
        active_days = int(np.sum(act_mask))
        exposure_pct = (100.0 * active_days / float(eff_days)) if eff_days > 0 else 0.0
    else:
        active_days = 0
        exposure_pct = 0.0

    abs_mdd = abs(peak_intraday_mdd)
    if active_days == 0 or eff_days == 0:
        calmar_excess = 0.0
    elif abs_mdd > 1e-6:
        calmar_excess = float(excess_cagr_pct / abs_mdd)
    else:
        calmar_excess = 99.0 if excess_cagr_pct > 0.0 else (-99.0 if excess_cagr_pct < 0.0 else 0.0)

    pnls = [float(t["net_pnl_usd"]) for t in sim_trades]
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x < 0]
    win_rate = len(wins) / max(1, len(sim_trades))
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean([abs(x) for x in losses])) if losses else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 1e-12 else (999.0 if avg_win > 0 else 0.0)

    # Exclude forced `end_of_window` MTM closeouts from `closed_roundtrips` and `htar`
    closed_trades = [t for t in sim_trades if str(t.get("exit_reason") or "") != "end_of_window"]
    closed_roundtrips = len(closed_trades)
    win_holds = [
        max(0.0, (int(t["close_ts_ms"]) - int(t["open_ts_ms"])) / 1000.0)
        for t in closed_trades
        if float(t["net_pnl_usd"]) > 0
    ]
    loss_holds = [
        max(0.0, (int(t["close_ts_ms"]) - int(t["open_ts_ms"])) / 1000.0)
        for t in closed_trades
        if float(t["net_pnl_usd"]) < 0
    ]
    htar = (
        float(np.median(win_holds) / max(float(np.median(loss_holds)), 1.0))
        if (win_holds and loss_holds)
        else 1.0
    )
    maes = [float(t.get("mae_pct") or 0.0) for t in sim_trades]
    max_trade_mae = max(maes) if maes else 0.0

    gross_price_pnl = sum(float(t.get("gross_pnl_usd") or 0.0) for t in sim_trades)
    total_fees = sum(float(t.get("fee_usd") or 0.0) for t in sim_trades)
    total_funding = sum(float(t.get("funding_usd") or 0.0) for t in sim_trades)
    total_net_pnl = final_eq - initial_equity

    gross_price_pct = (gross_price_pnl / max(initial_equity, 1e-12)) * 100.0
    fee_drag_pct = -(total_fees / max(initial_equity, 1e-12)) * 100.0
    funding_pnl_pct = (total_funding / max(initial_equity, 1e-12)) * 100.0
    pnl_ex_funding_pct = roi_pct - funding_pnl_pct

    # FUNDING_CONCENTRATION_RISK fires whenever |funding_pnl| / |total_pnl| > 0.50 (`VETO #11`)
    if abs(total_funding) > 1e-9 and (abs(total_funding) / max(abs(total_net_pnl), 1e-9)) > 0.50:
        if "FUNDING_CONCENTRATION_RISK" not in warnings:
            warnings.append("FUNDING_CONCENTRATION_RISK")

    sym_pnl: dict[str, float] = {}
    for t in sim_trades:
        s = str(t["symbol"])
        sym_pnl[s] = sym_pnl.get(s, 0.0) + float(t["net_pnl_usd"])
    pos_sym_pnls = sorted((v for v in sym_pnl.values() if v > 0), reverse=True)
    top3_share = (sum(pos_sym_pnls[:3]) / total_net_pnl) if (total_net_pnl > 1e-9 and pos_sym_pnls) else 0.0

    cal_days = max(1, len(daily_df)) if (daily_df is not None and not daily_df.empty) else max(1, int(round((end_ts_ms - start_ts_ms) / 86_400_000.0)))
    avg_eq = float(eff_df["mtm_equity"].mean()) if not eff_df.empty else (float(daily_df["mtm_equity"].mean()) if (daily_df is not None and not daily_df.empty) else float(initial_equity))
    ann_turnover = (total_turnover_usd / max(avg_eq, 1e-12)) * (365.0 / max(eff_days if eff_days > 0 else cal_days, 1))

    quarterly = compute_quarterly_stability(
        daily_df,
        benchmark_daily_rets=benchmark_daily_rets,
        min_quarter_days=min_quarter_days,
    )

    return {
        "window": {
            "start_ts_ms": int(start_ts_ms),
            "end_ts_ms": int(end_ts_ms),
            "calendar_days": int(cal_days),
            "effective_eval_days": int(eff_days),
        },
        "headline": {
            "roi_pct": round(roi_pct, 4),
            "cagr_pct": round(cagr_pct, 4),
            "excess_cagr_pct": round(excess_cagr_pct, 4),
            "rf_annual_pct": round(rf_ann, 4),
            "sharpe_ann": round(sharpe_ann, 4),
            "sharpe_excess_ann": round(sharpe_excess_ann, 4),
            "sharpe_log_excess_ann": round(sharpe_log_excess_ann, 4),
            "calmar_excess": round(calmar_excess, 4),
            "ann_vol_pct": round(ann_vol_pct, 4),
            "realized_mdd_pct": round(realized_mdd, 4),
            "peak_intraday_mdd_pct": round(peak_intraday_mdd, 4),
            "max_trade_mae_pct": round(max_trade_mae, 4),
            "win_rate": round(win_rate, 4),
            "payoff_ratio": round(payoff_ratio, 4),
            "htar": round(htar, 4),
            "trades_count": len(sim_trades),
            "closed_roundtrips": int(closed_roundtrips),
            "active_days": int(active_days),
            "exposure_pct": round(exposure_pct, 2),
            "gross_price_pnl_pct": round(gross_price_pct, 4),
            "fee_drag_pct": round(fee_drag_pct, 4),
            "funding_pnl_pct": round(funding_pnl_pct, 4),
            "pnl_ex_funding_pct": round(pnl_ex_funding_pct, 4),
            "top3_symbol_pnl_share": round(top3_share, 4),
            "annualized_turnover": round(ann_turnover, 4),
        },
        "quarterly_stability": quarterly,
        "warnings": warnings,
    }
