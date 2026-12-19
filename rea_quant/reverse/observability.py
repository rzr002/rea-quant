"""Causal Purged/Embargoed CV Observability Ceiling — v0.3 MTF/Derivative/Confounder/Nyquist hardened."""

from __future__ import annotations

import inspect
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import RobustScaler

from rea_quant.ingest.market_data import (
    _tf_to_ms,
    infer_bar_interval_sec,
    lookup_market_df,
    resample_ohlcv_causal,
)
from rea_quant.schema import LedgerBundle

BASE_FEATURE_COLS = [
    "ret_1",
    "ret_5",
    "ret_15",
    "ret_60",
    "ret_240",
    "bar_range_1",
    "range_60",
    "rv_60",
    "atr14_pct",
    "atr_rel_168",
    "dist_ema20_atr",
    "donchian40_pos",
    "zscore_20",
    "vol_surge_20",
    "funding_rate",
    "hour_sin",
    "hour_cos",
]
DERIVATIVE_FEATURE_COLS = [
    "funding_rate_last",
    "funding_rate_3p_mean",
    "funding_interval_h",
    "log_quote_vol_15m",
    "log_quote_vol_60m",
    "quote_vol_surge_24h",
    "mark_basis_1",
    "abs_mark_basis_15m",
    "abs_mark_basis_60m",
    "taker_buy_ratio_15m",
    "taker_buy_ratio_60m",
    "log_oi_usd",
    "oi_change_24h",
]
FEATURE_COLS = list(BASE_FEATURE_COLS)
CLOCK_FEATURES = frozenset({"hour_sin", "hour_cos"})
SYMBOL_FINGERPRINT_FEATURES = frozenset(
    {
        "bar_range_1",
        "atr14_pct",
        "rv_60",
        "range_60",
        "log_quote_vol_15m",
        "log_quote_vol_60m",
        "funding_rate",
        "funding_rate_last",
        "funding_rate_3p_mean",
        "funding_interval_h",
        "log_oi_usd",
        "oi_change_24h",
    }
)


def _is_symbol_fingerprint_feature(feature_name: str) -> bool:
    """Identify raw unnormalized cross-symbol scale/volatility level features (not self-normalized ratios)."""
    return (feature_name in SYMBOL_FINGERPRINT_FEATURES) or feature_name.endswith("_rv_20")
SCALE_DEPENDENT_FEATURES = frozenset({"log_quote_vol_15m", "log_quote_vol_60m", "log_oi_usd"})
MAX_FEATURE_BUDGET = 45

_LOGREG_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logreg(
    c_val: float = 0.2,
    class_weight: str | None = "balanced",
    max_iter: int = 500,
) -> LogisticRegression:
    """Version-safe LogisticRegression factory avoiding sklearn >=1.10 `C` FutureWarning (`AUD-V03-00`)."""
    if _LOGREG_USES_ALPHA:
        return LogisticRegression(alpha=1.0 / max(c_val, 1e-9), class_weight=class_weight, max_iter=max_iter)
    return LogisticRegression(C=c_val, class_weight=class_weight, max_iter=max_iter)


def align_causal_funding(
    ts_ms: np.ndarray,
    df: pd.DataFrame,
    funding_df: pd.DataFrame | None = None,
    bar_sec: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causally align funding settlements onto bar timestamps without double-shifting or future leakage.

    Returns `(funding_rate_last, funding_rate_3p_mean, funding_interval_h)`.
    - Standalone `funding_df`: joins strictly via `funding_time_ms <= ts_ms` (`merge_asof` backward).
    - Legacy sparse OHLCV `funding_rate` column (>50% zeros/NaNs): forward-fills non-zero settlements
      and applies `.shift(1)` so bar `t` never sees bar `t`'s settlement or future settlements.
    """
    n = len(ts_ms)
    if n == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    if funding_df is not None and not funding_df.empty and "funding_time_ms" in funding_df.columns:
        fdf = funding_df[["funding_time_ms", "funding_rate"]].dropna().sort_values("funding_time_ms").drop_duplicates("funding_time_ms").reset_index(drop=True)
        if not fdf.empty:
            fdf["funding_time_ms"] = fdf["funding_time_ms"].astype("int64")
            fdf["funding_rate"] = pd.to_numeric(fdf["funding_rate"], errors="coerce")
            fdf = fdf.dropna(subset=["funding_rate"]).reset_index(drop=True)
        if not fdf.empty:
            fdf["fr_3p"] = fdf["funding_rate"].rolling(3, min_periods=1).mean()
            diffs_h = fdf["funding_time_ms"].diff() / 3_600_000.0
            diffs_h = diffs_h.where((diffs_h >= 0.5) & (diffs_h <= 24.0))
            fdf["interval_h"] = diffs_h.ffill()
            left = pd.DataFrame({"ts_ms": ts_ms.astype("int64")})
            merged = pd.merge_asof(
                left,
                fdf[["funding_time_ms", "funding_rate", "fr_3p", "interval_h"]],
                left_on="ts_ms",
                right_on="funding_time_ms",
                direction="backward",
            )
            matched = merged["funding_time_ms"].notna()
            if matched.any():
                assert bool((merged.loc[matched, "funding_time_ms"] <= merged.loc[matched, "ts_ms"]).all()), (
                    "Causal funding alignment invariant violated: funding_time_ms > decision_ts_ms"
                )
            return (
                merged["funding_rate"].to_numpy(dtype=float),
                merged["fr_3p"].to_numpy(dtype=float),
                merged["interval_h"].to_numpy(dtype=float),
            )

    if "funding_rate" in df.columns:
        fr_raw = pd.to_numeric(df["funding_rate"], errors="coerce")
        zero_or_na_share = float((fr_raw.isna() | (fr_raw == 0.0)).mean())
        if zero_or_na_share > 0.50:
            nz_mask = fr_raw.notna() & (fr_raw != 0.0)
            if nz_mask.any():
                nz_idx = np.flatnonzero(nz_mask.to_numpy())
                nz_ts = ts_ms[nz_idx]
                nz_vals = fr_raw.iloc[nz_idx].to_numpy(dtype=float)
                # Compute 3-settlement rolling mean & causal interval strictly across settlement events
                nz_3p = pd.Series(nz_vals).rolling(3, min_periods=1).mean().to_numpy(dtype=float)
                nz_int = np.full(len(nz_idx), np.nan, dtype=float)
                for k in range(1, len(nz_idx)):
                    dt_h = (int(nz_ts[k]) - int(nz_ts[k - 1])) / 3_600_000.0
                    if 0.5 <= dt_h <= 24.0:
                        nz_int[k] = dt_h
                    elif k > 1:
                        nz_int[k] = nz_int[k - 1]
                s_last = pd.Series(np.nan, index=df.index, dtype=float)
                s_3p = pd.Series(np.nan, index=df.index, dtype=float)
                s_int = pd.Series(np.nan, index=df.index, dtype=float)
                s_last.iloc[nz_idx] = nz_vals
                s_3p.iloc[nz_idx] = nz_3p
                s_int.iloc[nz_idx] = nz_int
                # Strictly causal ffill + shift(1): bar t sees ONLY settlements <= t-1!
                return (
                    s_last.ffill().shift(1).to_numpy(dtype=float),
                    s_3p.ffill().shift(1).to_numpy(dtype=float),
                    s_int.ffill().shift(1).to_numpy(dtype=float),
                )
        else:
            # Dense continuous funding column (e.g. hourly synthetic funding) -> causal shift(1)
            fr_clean = fr_raw.ffill()
            fr_3p = fr_clean.rolling(3, min_periods=1).mean()
            int_h = np.full(n, max(1.0, bar_sec / 3600.0), dtype=float)
            int_h[0] = np.nan
            return (
                fr_clean.shift(1).to_numpy(dtype=float),
                fr_3p.shift(1).to_numpy(dtype=float),
                int_h,
            )

    return np.zeros(n, dtype=float), np.zeros(n, dtype=float), np.full(n, np.nan, dtype=float)


def join_causal_htf_features(
    base_feats: pd.DataFrame,
    mtf_dfs: dict[str, pd.DataFrame],
    primary_bar_ms: int,
) -> pd.DataFrame:
    """Join higher-timeframe causal features enforcing `available_ts_ms = bar_open_ts_ms + bar_ms <= decision_ts_ms`."""
    if not mtf_dfs or base_feats.empty:
        return base_feats
    out = base_feats.copy()
    left_ts = out[["ts_ms"]].copy()
    left_ts["ts_ms"] = left_ts["ts_ms"].astype("int64")

    for tf_name in sorted(mtf_dfs.keys(), key=_tf_to_ms):
        hdf = mtf_dfs[tf_name]
        if hdf is None or len(hdf) < 25:
            continue
        htf_bar_ms = _tf_to_ms(tf_name)
        if htf_bar_ms <= primary_bar_ms:
            continue
        ordered = hdf.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        c = ordered["close"].astype(float).clip(lower=1e-6)
        h = ordered["high"].astype(float)
        l = ordered["low"].astype(float)
        c_prev = c.shift(1).clip(lower=1e-6)
        log_r = np.log(c / c_prev)
        tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
        atr14 = tr.rolling(14, min_periods=5).mean()
        ema20 = c.ewm(span=20, adjust=False).mean()
        d_hi = h.rolling(20, min_periods=8).max()
        d_lo = l.rolling(20, min_periods=8).min()
        look_k = 5 if htf_bar_ms >= 86_400_000 else 6

        htf_tbl = pd.DataFrame(
            {
                "available_ts_ms": ordered["ts_ms"].astype("int64") + int(htf_bar_ms),
                f"htf_{tf_name}_ret_1": c / c_prev - 1.0,
                f"htf_{tf_name}_ret_{look_k}": c / c.shift(look_k).clip(lower=1e-6) - 1.0,
                f"htf_{tf_name}_dist_ema20_atr": (c - ema20) / atr14.replace(0, np.nan),
                f"htf_{tf_name}_donchian20_pos": (c - d_lo) / (d_hi - d_lo).replace(0, np.nan),
                f"htf_{tf_name}_rv_20": np.sqrt((log_r**2).rolling(20, min_periods=8).sum()),
            }
        ).sort_values("available_ts_ms")

        joined = pd.merge_asof(
            left_ts,
            htf_tbl,
            left_on="ts_ms",
            right_on="available_ts_ms",
            direction="backward",
        )
        matched = joined["available_ts_ms"].notna()
        if matched.any():
            assert bool((joined.loc[matched, "available_ts_ms"] <= joined.loc[matched, "ts_ms"]).all()), (
                f"MTF causal join violated for {tf_name}: available_ts_ms > decision_ts_ms"
            )
        for col in htf_tbl.columns:
            if col != "available_ts_ms":
                out[col] = joined[col].to_numpy(dtype=float)

    return out


def select_dev_benchmarks(
    market_ohlcv: dict[str, pd.DataFrame],
    benchmarks_spec: str = "auto",
    max_benchmarks: int = 2,
) -> list[str]:
    """Zero-hardcoded benchmark selector ranked strictly by Dev quote volume (or explicit CSV override)."""
    spec = (benchmarks_spec or "auto").strip()
    if spec.lower() == "none" or not market_ohlcv:
        return []
    if spec.lower() != "auto":
        picked: list[str] = []
        for raw in spec.split(","):
            sym = raw.strip().upper()
            if sym and sym in market_ohlcv and sym not in picked:
                picked.append(sym)
        return picked[:max_benchmarks]

    # Data-driven quote volume ranking strictly over the provided (already Dev-truncated) market_ohlcv
    scored: list[tuple[float, str]] = []
    for sym, df in sorted(market_ohlcv.items()):
        if df is None or len(df) < 30 or df.attrs.get("series_type") == "probability_curve":
            continue
        if "quote_volume" in df.columns and df["quote_volume"].notna().any():
            tot_qv = float(pd.to_numeric(df["quote_volume"], errors="coerce").fillna(0.0).sum())
        else:
            c = pd.to_numeric(df["close"], errors="coerce").fillna(0.0)
            v = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
            tot_qv = float((c * v).sum())
        scored.append((tot_qv, sym))
    scored.sort(key=lambda x: (-x[0], x[1]))
    limit = 1 if len(scored) < 6 else max_benchmarks
    return [sym for _, sym in scored[:limit]]


def join_causal_benchmark_features(
    base_feats: pd.DataFrame,
    symbol: str,
    benchmark_dfs: list[tuple[str, pd.DataFrame]],
    sym_ret_24h: np.ndarray | None = None,
) -> pd.DataFrame:
    """Join benchmark causal return/trend features via strict `available_ts_ms <= decision_ts_ms`."""
    if not benchmark_dfs or base_feats.empty:
        return base_feats
    out = base_feats.copy()
    left_ts = out[["ts_ms"]].copy()
    left_ts["ts_ms"] = left_ts["ts_ms"].astype("int64")

    for idx_b, (bsym, bdf) in enumerate(benchmark_dfs[:2]):
        if bdf is None or len(bdf) < 30:
            continue
        b_bar_sec = infer_bar_interval_sec(bdf)
        b_bar_ms = max(1_000, int(round(b_bar_sec * 1000.0)))
        bars_24h = max(1, int(round(86_400.0 / max(b_bar_sec, 1.0))))
        ordered = bdf.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        c = ordered["close"].astype(float).clip(lower=1e-6)
        ema20 = c.ewm(span=20, adjust=False).mean()
        btbl = pd.DataFrame(
            {
                "available_ts_ms": ordered["ts_ms"].astype("int64") + b_bar_ms,
                f"bench{idx_b}_ret_24h": c / c.shift(bars_24h).clip(lower=1e-6) - 1.0,
                f"bench{idx_b}_dist_ema20": c / ema20.clip(lower=1e-6) - 1.0,
            }
        ).sort_values("available_ts_ms")
        joined = pd.merge_asof(
            left_ts,
            btbl,
            left_on="ts_ms",
            right_on="available_ts_ms",
            direction="backward",
        )
        matched = joined["available_ts_ms"].notna()
        if matched.any():
            assert bool((joined.loc[matched, "available_ts_ms"] <= joined.loc[matched, "ts_ms"]).all()), (
                f"Benchmark causal join violated for {bsym}"
            )
        b_ret = joined[f"bench{idx_b}_ret_24h"].to_numpy(dtype=float)
        out[f"bench{idx_b}_ret_24h"] = b_ret
        out[f"bench{idx_b}_dist_ema20"] = joined[f"bench{idx_b}_dist_ema20"].to_numpy(dtype=float)
        if idx_b == 0 and sym_ret_24h is not None and len(sym_ret_24h) == len(out):
            out["rel_ret_vs_bench0_24h"] = sym_ret_24h - b_ret

    return out


def build_causal_features(
    df: pd.DataFrame,
    funding_df: pd.DataFrame | None = None,
    oi_df: pd.DataFrame | None = None,
    mtf_dfs: dict[str, pd.DataFrame] | None = None,
    benchmark_dfs: list[tuple[str, pd.DataFrame]] | None = None,
    symbol: str = "",
) -> pd.DataFrame:
    """Build strictly lagged (`<= t-1` completed bar) causal market, derivative, MTF & benchmark features."""
    bar_sec = infer_bar_interval_sec(df)
    bar_ms = max(1_000, int(round(bar_sec * 1000.0)))
    bars_15m = max(1, int(round(900.0 / max(bar_sec, 1.0))))
    bars_60m = max(1, int(round(3_600.0 / max(bar_sec, 1.0))))
    bars_24h = max(1, int(round(86_400.0 / max(bar_sec, 1.0))))

    ts_arr = df["ts_ms"].astype("int64").to_numpy()
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float).replace(0, np.nan)
    c_safe = c.clip(lower=1e-6)
    c_prev_safe = c.shift(1).clip(lower=1e-6)
    log_r = np.log(c_safe / c_prev_safe)

    tr = np.maximum(h - l, np.maximum((h - c.shift(1)).abs(), (l - c.shift(1)).abs()))
    atr14_abs = tr.rolling(14, min_periods=5).mean()
    atr14 = atr14_abs / c_safe
    atr_med = atr14.rolling(168, min_periods=20).median().replace(0, np.nan)
    atr_rel = atr14 / atr_med
    ema20 = c.ewm(span=20, adjust=False).mean()
    dist_ema20_atr = (c - ema20) / atr14_abs.replace(0, np.nan)

    donch_hi = h.rolling(40, min_periods=15).max()
    donch_lo = l.rolling(40, min_periods=15).min()
    donch_pos = (c - donch_lo) / (donch_hi - donch_lo).replace(0, np.nan)
    ma20 = c.rolling(20, min_periods=10).mean()
    sd20 = c.rolling(20, min_periods=10).std()
    z20 = (c - ma20) / sd20.replace(0, np.nan)
    vol_ma = v.rolling(20, min_periods=5).mean()
    vol_surge = v / vol_ma.replace(0, np.nan)

    # Time-based dollar-flow features (always scaled by inferred bar_sec!)
    if "quote_volume" in df.columns and df["quote_volume"].notna().any():
        qv = pd.to_numeric(df["quote_volume"], errors="coerce").clip(lower=0.0)
    else:
        qv = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).clip(lower=0.0) * c_safe
    qv_15m = qv.rolling(bars_15m, min_periods=1).sum()
    qv_60m = qv.rolling(bars_60m, min_periods=1).sum()
    qv_24h = qv.rolling(bars_24h, min_periods=max(1, min(bars_24h, bars_60m))).sum()
    qv_surge_24h = qv_60m / (qv_24h / 24.0).replace(0, np.nan)

    dt = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    hr = dt.dt.hour + dt.dt.minute / 60.0

    # Strictly causal funding alignment (NEVER 24m rolling sum on 1m bars!)
    fr_last, fr_3p, fr_int_h = align_causal_funding(ts_arr, df, funding_df=funding_df, bar_sec=bar_sec)

    cols_to_shift: dict[str, pd.Series] = {
        "ret_1": c / c_prev_safe - 1.0,
        "ret_5": c / c.shift(5).clip(lower=1e-6) - 1.0,
        "ret_15": c / c.shift(15).clip(lower=1e-6) - 1.0,
        "ret_60": c / c.shift(60).clip(lower=1e-6) - 1.0,
        "ret_240": c / c.shift(240).clip(lower=1e-6) - 1.0,
        "bar_range_1": (h - l) / c_safe,
        "range_60": h.rolling(60, min_periods=15).max() / l.rolling(60, min_periods=15).min().clip(lower=1e-6) - 1.0,
        "rv_60": np.sqrt((log_r**2).rolling(60, min_periods=15).sum()),
        "atr14_pct": atr14,
        "atr_rel_168": atr_rel,
        "dist_ema20_atr": dist_ema20_atr,
        "donchian40_pos": donch_pos,
        "zscore_20": z20,
        "vol_surge_20": vol_surge,
        "hour_sin": np.sin(2.0 * np.pi * hr / 24.0),
        "hour_cos": np.cos(2.0 * np.pi * hr / 24.0),
        "log_quote_vol_15m": np.log1p(qv_15m.clip(lower=0.0)),
        "log_quote_vol_60m": np.log1p(qv_60m.clip(lower=0.0)),
        "quote_vol_surge_24h": qv_surge_24h,
    }

    if "mark_close" in df.columns and df["mark_close"].notna().any():
        mc = pd.to_numeric(df["mark_close"], errors="coerce").clip(lower=1e-6)
        mb = (c - mc) / mc
        cols_to_shift["mark_basis_1"] = mb
        cols_to_shift["abs_mark_basis_15m"] = mb.abs().rolling(bars_15m, min_periods=1).mean()
        cols_to_shift["abs_mark_basis_60m"] = mb.abs().rolling(bars_60m, min_periods=1).mean()

    if "taker_buy_ratio" in df.columns and df["taker_buy_ratio"].notna().any():
        tbr = pd.to_numeric(df["taker_buy_ratio"], errors="coerce").clip(0.0, 1.0)
        cols_to_shift["taker_buy_ratio_15m"] = tbr.rolling(bars_15m, min_periods=1).mean()
        cols_to_shift["taker_buy_ratio_60m"] = tbr.rolling(bars_60m, min_periods=1).mean()

    data: dict[str, Any] = {"ts_ms": df["ts_ms"].astype("int64")}
    for col_name, ser in cols_to_shift.items():
        data[col_name] = ser.shift(1)

    # Funding features are ALREADY strictly causal (aligned via <= ts_ms or ffill().shift(1)) — no double shift!
    data["funding_rate"] = np.where(np.isfinite(fr_last), fr_last, 0.0)
    data["funding_rate_last"] = fr_last
    data["funding_rate_3p_mean"] = fr_3p
    data["funding_interval_h"] = fr_int_h

    raw = pd.DataFrame(data)

    # Optional causal OI join (`available_ts_ms = ts_ms + oi_bar_ms <= decision_ts_ms`)
    if oi_df is not None and not oi_df.empty and "open_interest_usd" in oi_df.columns:
        oi_bar_sec = infer_bar_interval_sec(oi_df)
        oi_bar_ms = max(1_000, int(round(oi_bar_sec * 1000.0)))
        oi_24h_bars = max(1, int(round(86_400.0 / max(oi_bar_sec, 1.0))))
        o_ord = oi_df.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        oi_val = pd.to_numeric(o_ord["open_interest_usd"], errors="coerce").clip(lower=0.0)
        oi_tbl = pd.DataFrame(
            {
                "available_ts_ms": o_ord["ts_ms"].astype("int64") + oi_bar_ms,
                "log_oi_usd": np.log1p(oi_val),
                "oi_change_24h": oi_val / oi_val.shift(oi_24h_bars).replace(0, np.nan) - 1.0,
            }
        ).sort_values("available_ts_ms")
        joined_oi = pd.merge_asof(
            raw[["ts_ms"]],
            oi_tbl,
            left_on="ts_ms",
            right_on="available_ts_ms",
            direction="backward",
        )
        matched_oi = joined_oi["available_ts_ms"].notna()
        if matched_oi.any():
            assert bool((joined_oi.loc[matched_oi, "available_ts_ms"] <= joined_oi.loc[matched_oi, "ts_ms"]).all()), (
                "Causal OI join invariant violated"
            )
        raw["log_oi_usd"] = joined_oi["log_oi_usd"].to_numpy(dtype=float)
        raw["oi_change_24h"] = joined_oi["oi_change_24h"].to_numpy(dtype=float)

    if mtf_dfs:
        raw = join_causal_htf_features(raw, mtf_dfs, primary_bar_ms=bar_ms)

    if benchmark_dfs:
        sym_ret_24h = (c / c.shift(bars_24h).clip(lower=1e-6) - 1.0).shift(1).to_numpy(dtype=float)
        raw = join_causal_benchmark_features(raw, symbol, benchmark_dfs, sym_ret_24h=sym_ret_24h)

    return raw


def build_cross_sectional_rank_map(
    market_ohlcv: dict[str, pd.DataFrame],
    lookback_bars: int = 60,
) -> dict[str, pd.Series]:
    """Compute strictly lagged cross-sectional relative-strength percentile ranks when >= 3 symbols align."""
    if len(market_ohlcv) < 3:
        return {}
    steps = {sym: int(round(infer_bar_interval_sec(df))) for sym, df in market_ohlcv.items() if len(df) >= 80}
    if len(steps) < 3:
        return {}
    modal_step = Counter(steps.values()).most_common(1)[0][0]
    compat_syms = [s for s, st in steps.items() if st == modal_step]
    if len(compat_syms) < 3:
        return {}

    ret_cols: dict[str, pd.Series] = {}
    for sym in compat_syms:
        df = market_ohlcv[sym]
        c = df["close"].astype(float).clip(lower=1e-6)
        r = (c / c.shift(lookback_bars).clip(lower=1e-6) - 1.0).shift(1)
        ret_cols[sym] = pd.Series(r.to_numpy(dtype=float), index=df["ts_ms"].to_numpy(dtype=np.int64))
    panel = pd.DataFrame(ret_cols)
    if panel.empty or panel.shape[1] < 3:
        return {}
    ranks = panel.rank(axis=1, pct=True)
    return {sym: ranks[sym] for sym in compat_syms if sym in ranks.columns}


def _cliffs_delta(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
    """Fast rank-based Cliff's delta effect size in [-1, 1]."""
    if len(x_pos) == 0 or len(x_neg) == 0:
        return 0.0
    u_stat, _ = stats.mannwhitneyu(x_pos, x_neg, alternative="two-sided")
    return float(2.0 * u_stat / (len(x_pos) * len(x_neg)) - 1.0)


def _run_time_purged_cv_logreg(
    ts_all: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    purge_ms: int,
    embargo_ms: int,
) -> tuple[np.ndarray, int, int, list[float]]:
    """Chronological Purged & Embargoed K-Fold CV strictly over wall-clock timestamps across all symbols."""
    n_tot = len(y)
    oof_probs = np.full(n_tot, np.nan)
    valid_folds = 0
    pos_lift_folds = 0
    fold_rocs: list[float] = []

    uniq_ts = np.unique(ts_all)
    if len(uniq_ts) < k + 2:
        return oof_probs, 0, 0, fold_rocs
    t_bounds = np.quantile(uniq_ts, np.linspace(0.0, 1.0, k + 1))

    for f_idx in range(k):
        t0 = int(t_bounds[f_idx])
        t1 = int(t_bounds[f_idx + 1])
        if f_idx == k - 1:
            test_mask = (ts_all >= t0) & (ts_all <= t1)
        else:
            test_mask = (ts_all >= t0) & (ts_all < t1)

        train_mask = ~test_mask
        train_mask &= ~((ts_all >= t0 - purge_ms) & (ts_all < t0))
        train_mask &= ~((ts_all >= t1) & (ts_all <= t1 + embargo_ms))

        if y[train_mask].sum() < 4 or (y[train_mask] == 0).sum() < 4 or y[test_mask].sum() < 1 or (y[test_mask] == 0).sum() < 1:
            continue

        X_tr_raw = X[train_mask].copy()
        X_te_raw = X[test_mask].copy()
        valid_cols = np.isfinite(X_tr_raw).any(axis=0)
        if not valid_cols.any():
            continue
        X_tr_raw[:, ~valid_cols] = 0.0
        X_te_raw[:, ~valid_cols] = 0.0
        scaler = RobustScaler()
        X_tr = np.clip(np.nan_to_num(scaler.fit_transform(X_tr_raw), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        X_te = np.clip(np.nan_to_num(scaler.transform(X_te_raw), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
        clf = _make_logreg(c_val=0.2, class_weight="balanced", max_iter=500)
        clf.fit(X_tr, y[train_mask])
        probs = clf.predict_proba(X_te)[:, 1]
        oof_probs[test_mask] = probs
        valid_folds += 1
        f_roc = float(roc_auc_score(y[test_mask], probs))
        fold_rocs.append(f_roc)
        f_ap = average_precision_score(y[test_mask], probs)
        f_base = float(y[test_mask].mean())
        if f_base > 0 and (f_ap / f_base) > 1.5:
            pos_lift_folds += 1

    return oof_probs, valid_folds, pos_lift_folds, fold_rocs


def _run_time_purged_cv_hgbc(
    ts_all: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    purge_ms: int,
    embargo_ms: int,
    max_neg_rows: int = 40_000,
) -> tuple[float | None, float | None]:
    """Bounded shallow HistGradientBoostingClassifier Purged-CV (fast <0.5s, zero warnings)."""
    n_pos = int(y.sum())
    if n_pos < 25:
        return None, None

    neg_idx = np.flatnonzero(y == 0)
    pos_idx = np.flatnonzero(y == 1)
    if len(neg_idx) > max_neg_rows:
        keep_neg = neg_idx[np.linspace(0, len(neg_idx) - 1, max_neg_rows, dtype=int)]
        keep_idx = np.sort(np.concatenate([pos_idx, keep_neg]))
        ts_h, X_h, y_h = ts_all[keep_idx], X[keep_idx], y[keep_idx]
    else:
        ts_h, X_h, y_h = ts_all, X, y

    uniq_ts = np.unique(ts_h)
    if len(uniq_ts) < k + 2:
        return None, None
    t_bounds = np.quantile(uniq_ts, np.linspace(0.0, 1.0, k + 1))

    oof = np.full(len(y_h), np.nan)
    fold_rocs: list[float] = []
    for f_idx in range(k):
        t0 = int(t_bounds[f_idx])
        t1 = int(t_bounds[f_idx + 1])
        test_mask = (ts_h >= t0) & (ts_h <= t1) if f_idx == k - 1 else (ts_h >= t0) & (ts_h < t1)
        train_mask = ~test_mask
        train_mask &= ~((ts_h >= t0 - purge_ms) & (ts_h < t0))
        train_mask &= ~((ts_h >= t1) & (ts_h <= t1 + embargo_ms))
        if y_h[train_mask].sum() < 6 or (y_h[train_mask] == 0).sum() < 6 or y_h[test_mask].sum() < 1 or (y_h[test_mask] == 0).sum() < 1:
            continue
        X_tr = np.where(np.isfinite(X_h[train_mask]), X_h[train_mask], np.nan)
        X_te = np.where(np.isfinite(X_h[test_mask]), X_h[test_mask], np.nan)
        if not np.isfinite(X_tr).any():
            continue
        pos_w = float((y_h[train_mask] == 0).sum()) / max(1.0, float(y_h[train_mask].sum()))
        sample_w = np.where(y_h[train_mask] == 1, pos_w, 1.0)
        clf = HistGradientBoostingClassifier(
            max_iter=60,
            max_depth=3,
            min_samples_leaf=30,
            l2_regularization=5.0,
            random_state=42,
        )
        clf.fit(X_tr, y_h[train_mask], sample_weight=sample_w)
        probs = clf.predict_proba(X_te)[:, 1]
        oof[test_mask] = probs
        fold_rocs.append(float(roc_auc_score(y_h[test_mask], probs)))

    ok = ~np.isnan(oof)
    if ok.sum() < 40 or y_h[ok].sum() < 6 or not fold_rocs:
        return None, None
    pooled = float(roc_auc_score(y_h[ok], oof[ok]))
    mean_fold = float(np.mean(fold_rocs))
    return round(pooled, 4), round(mean_fold, 4)


def _evaluate_direction_observability(
    ts_all: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    bar_ms: int = 60_000,
    med_hold_ms: int | None = None,
    n_splits: int = 5,
    max_neg_rows: int = 250_000,
    unique_symbols_count: int = 1,
) -> dict[str, Any]:
    """Globally time-sorted Purged/Embargoed CV with hold-calibrated purge, dual LogReg+HGBC & confounder guard."""
    order_ts = np.argsort(ts_all, kind="mergesort")
    ts_all = ts_all[order_ts]
    X = X[order_ts]
    y = y[order_ts]

    n_pos = int(y.sum())
    n_tot_full = len(y)
    base_rate_full = n_pos / max(1, n_tot_full)
    if n_pos < 8 or n_tot_full < 50:
        return {"sample_pos": n_pos, "sample_total": n_tot_full, "status": "INSUFFICIENT_SAMPLES"}

    neg_idx = np.flatnonzero(y == 0)
    pos_idx = np.flatnonzero(y == 1)
    if len(neg_idx) > max_neg_rows:
        keep_neg = neg_idx[np.linspace(0, len(neg_idx) - 1, max_neg_rows, dtype=int)]
        keep_idx = np.sort(np.concatenate([pos_idx, keep_neg]))
        ts_eval = ts_all[keep_idx]
        X_eval = X[keep_idx]
        y_eval = y[keep_idx]
    else:
        ts_eval, X_eval, y_eval = ts_all, X, y

    # Enforce >= 50% Dev finite coverage floor before CV / rule induction (`VETO #4`)
    kept_indices: list[int] = []
    kept_names: list[str] = []
    excluded_low_cov: list[dict[str, Any]] = []
    for j, fname in enumerate(feature_names):
        cov = float(np.isfinite(X_eval[:, j]).mean())
        if cov < 0.50:
            excluded_low_cov.append(
                {
                    "feature": fname,
                    "finite_coverage": round(cov, 4),
                    "reason": "BELOW_50PCT_DEV_COVERAGE_FLOOR",
                }
            )
        else:
            kept_indices.append(j)
            kept_names.append(fname)

    if not kept_indices:
        return {
            "sample_pos": n_pos,
            "sample_total": n_tot_full,
            "status": "NO_VALID_FEATURES",
            "excluded_low_coverage_features": excluded_low_cov,
        }

    X_eval = X_eval[:, kept_indices]
    feature_names = kept_names

    # Hold-calibrated purge & embargo (`VETO #6` — fixes coarse-bar 30*bar_ms wipeout!)
    window_span_ms = max(bar_ms, int(ts_eval[-1] - ts_eval[0]))
    eff_hold_ms = int(med_hold_ms) if (med_hold_ms is not None and med_hold_ms > 0) else int(bar_ms)
    cap_ms = max(int(bar_ms), int(0.10 * window_span_ms))
    purge_ms = min(max(2 * eff_hold_ms, 2 * int(bar_ms)), cap_ms)
    embargo_ms = purge_ms

    k = min(n_splits, max(2, n_pos // 4))
    oof_probs, valid_folds, pos_lift_folds, fold_rocs = _run_time_purged_cv_logreg(
        ts_eval, X_eval, y_eval, k=k, purge_ms=purge_ms, embargo_ms=embargo_ms
    )

    ok = ~np.isnan(oof_probs)
    if ok.sum() < 20 or y_eval[ok].sum() < 6 or not fold_rocs:
        return {
            "sample_pos": n_pos,
            "sample_total": n_tot_full,
            "status": "INSUFFICIENT_OOF_FOLDS",
            "purge_ms": purge_ms,
            "embargo_ms": embargo_ms,
            "valid_folds": valid_folds,
            "excluded_low_coverage_features": excluded_low_cov,
        }

    y_ok = y_eval[ok]
    p_ok = oof_probs[ok]
    br_ok = float(y_ok.mean())
    pooled_roc = float(roc_auc_score(y_ok, p_ok))
    mean_fold_roc = float(np.mean(fold_rocs))
    logreg_eff_roc = min(mean_fold_roc, pooled_roc)

    # Bounded shallow HGBC (nonlinear sanity check, capped 40k neg rows, zero warnings)
    hgbc_pooled_roc, hgbc_mean_fold_roc = _run_time_purged_cv_hgbc(
        ts_eval, X_eval, y_eval, k=k, purge_ms=purge_ms, embargo_ms=embargo_ms
    )
    hgbc_active = hgbc_pooled_roc is not None and hgbc_mean_fold_roc is not None
    hgbc_eff_roc = (
        min(float(hgbc_mean_fold_roc), float(hgbc_pooled_roc))
        if hgbc_active
        else 0.0
    )
    hgbc_wins = hgbc_active and (hgbc_eff_roc > logreg_eff_roc)
    effective_roc = hgbc_eff_roc if hgbc_wins else logreg_eff_roc
    win_pooled_roc = float(hgbc_pooled_roc) if hgbc_wins else pooled_roc
    win_mean_fold_roc = float(hgbc_mean_fold_roc) if hgbc_wins else mean_fold_roc

    ap = float(average_precision_score(y_ok, p_ok))
    pr_lift = ap / max(br_ok, 1e-9)
    q95 = float(np.percentile(p_ok, 95))
    top5_mask = p_ok >= q95
    lift_at_5 = float(y_ok[top5_mask].mean() / max(br_ok, 1e-9)) if top5_mask.any() else 1.0

    # Price-only ROC-AUC (excluding hour_sin/hour_cos)
    price_cols = [j for j, fn in enumerate(feature_names) if fn not in CLOCK_FEATURES]
    price_only_roc = None
    if len(price_cols) >= 3:
        p_oof, _, _, p_frocs = _run_time_purged_cv_logreg(
            ts_eval, X_eval[:, price_cols], y_eval, k=k, purge_ms=purge_ms, embargo_ms=embargo_ms
        )
        p_ok_m = ~np.isnan(p_oof)
        if p_ok_m.sum() >= 20 and y_eval[p_ok_m].sum() >= 6 and p_frocs:
            price_only_roc = round(min(float(np.mean(p_frocs)), float(roc_auc_score(y_eval[p_ok_m], p_oof[p_ok_m]))), 4)

    # Symbol-fingerprint-free ROC-AUC on multi-symbol books (>= 2 symbols, `v0.4.1`, HGBC-consistent `v0.5.0`)
    sym_fp_free_roc = None
    if unique_symbols_count >= 2:
        sf_cols = [j for j, fn in enumerate(feature_names) if not _is_symbol_fingerprint_feature(fn)]
        if len(sf_cols) >= 3:
            sf_candidates: list[float] = []
            sf_oof, _, _, sf_frocs = _run_time_purged_cv_logreg(
                ts_eval, X_eval[:, sf_cols], y_eval, k=k, purge_ms=purge_ms, embargo_ms=embargo_ms
            )
            sf_ok = ~np.isnan(sf_oof)
            if sf_ok.sum() >= 20 and y_eval[sf_ok].sum() >= 6 and sf_frocs:
                sf_lr_eff = min(float(np.mean(sf_frocs)), float(roc_auc_score(y_eval[sf_ok], sf_oof[sf_ok])))
                sf_candidates.append(sf_lr_eff)
            if hgbc_wins:
                sf_hgbc_pooled, sf_hgbc_mfold = _run_time_purged_cv_hgbc(
                    ts_eval, X_eval[:, sf_cols], y_eval, k=k, purge_ms=purge_ms, embargo_ms=embargo_ms
                )
                if sf_hgbc_pooled is not None and sf_hgbc_mfold is not None:
                    sf_hgbc_eff = min(float(sf_hgbc_mfold), float(sf_hgbc_pooled))
                    sf_candidates.append(sf_hgbc_eff)
            if sf_candidates:
                sym_fp_free_roc = round(max(sf_candidates), 4)

    warnings_dir: list[str] = []
    sym_fp_confounded = bool(sym_fp_free_roc is not None and (effective_roc - sym_fp_free_roc) > 0.08)
    if (win_pooled_roc - win_mean_fold_roc) > 0.08 or sym_fp_confounded:
        warnings_dir.append("CONFOUNDED_BY_ACTIVITY_OR_SYMBOL_BASE_RATE")
    if sym_fp_confounded and sym_fp_free_roc is not None:
        effective_roc = min(effective_roc, float(sym_fp_free_roc))

    # Univariate screen (Cliff's delta + safe DCR + Mann-Whitney BH-FDR)
    uni_rows: list[dict[str, Any]] = []
    for j, fname in enumerate(feature_names):
        col = X_eval[:, j]
        pos_v = col[(y_eval == 1) & np.isfinite(col)]
        neg_v = col[(y_eval == 0) & np.isfinite(col)]
        if len(pos_v) < 5 or len(neg_v) < 20 or np.std(neg_v) < 1e-12:
            continue
        _, pv = stats.mannwhitneyu(pos_v, neg_v, alternative="two-sided")
        delta = _cliffs_delta(pos_v, neg_v)
        iqr_pos = float(np.percentile(pos_v, 75) - np.percentile(pos_v, 25))
        iqr_neg = float(np.percentile(neg_v, 75) - np.percentile(neg_v, 25))
        dcr: float | None = round(iqr_pos / iqr_neg, 4) if iqr_neg > 1e-9 else None
        uni_rows.append(
            {
                "feature": fname,
                "cliffs_delta": round(delta, 4),
                "dcr_iqr_ratio": dcr,
                "pos_median": round(float(np.median(pos_v)), 6),
                "flat_median": round(float(np.median(neg_v)), 6),
                "p_value": float(pv),
            }
        )

    fdr_hits = 0
    if uni_rows:
        m = len(uni_rows)
        order = np.argsort([r["p_value"] for r in uni_rows])
        for rank, idx in enumerate(order, start=1):
            q = min(1.0, uni_rows[idx]["p_value"] * m / rank)
            uni_rows[idx]["fdr_q"] = round(q, 5)
            uni_rows[idx]["p_value"] = round(uni_rows[idx]["p_value"], 6)
            dcr_v = uni_rows[idx]["dcr_iqr_ratio"]
            dcr_hit = (dcr_v is not None) and (dcr_v <= 0.70)
            if q < 0.10 and (abs(uni_rows[idx]["cliffs_delta"]) >= 0.18 or dcr_hit):
                fdr_hits += 1
        uni_rows.sort(
            key=lambda r: max(
                abs(r["cliffs_delta"]),
                max(0.0, 1.0 - r["dcr_iqr_ratio"]) if r["dcr_iqr_ratio"] is not None else 0.0,
            ),
            reverse=True,
        )

    return {
        "status": "OK",
        "sample_pos": n_pos,
        "sample_total": n_tot_full,
        "base_rate": round(base_rate_full, 6),
        "purge_ms": int(purge_ms),
        "embargo_ms": int(embargo_ms),
        "valid_folds": valid_folds,
        "positive_lift_folds": pos_lift_folds,
        "roc_auc": round(effective_roc, 4),
        "effective_roc_auc": round(effective_roc, 4),
        "pooled_roc_auc": round(pooled_roc, 4),
        "mean_fold_roc_auc": round(mean_fold_roc, 4),
        "hgbc_pooled_roc_auc": hgbc_pooled_roc,
        "hgbc_mean_fold_roc_auc": hgbc_mean_fold_roc,
        "price_only_roc_auc": price_only_roc,
        "symbol_fingerprint_free_roc_auc": sym_fp_free_roc,
        "pr_auc": round(ap, 5),
        "pr_lift": round(pr_lift, 3),
        "lift_at_5pct": round(lift_at_5, 3),
        "fdr_significant_features": fdr_hits,
        "excluded_low_coverage_features": excluded_low_cov,
        "warnings": warnings_dir,
        "top_features": uni_rows[:10],
    }


_TRUNCATED_HOLD_FLAGS = frozenset({"mid_position_truncated_open", "truncated_start_carry_in"})


def _compute_sub_bar_blind_spot(bundle: LedgerBundle, med_bar_sec: float) -> dict[str, Any]:
    """Nyquist sub-bar execution blind-spot audit with 1s-bar coverage exemption (`XM-V03-04`, `VETO #7`, `RFC-OBS-TRUNC-RED-08`)."""
    all_closed = [
        p
        for p in bundle.positions
        if p.close_ts_ms is not None
        and p.open_ts_ms > 0
        and p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED")
    ]
    closed = [p for p in all_closed if not (_TRUNCATED_HOLD_FLAGS & set(p.flags or ()))]
    excluded_truncated_positions = len(all_closed) - len(closed)
    same_bar_hits = 0
    sub_bar_hits = 0
    sub_60s_hits = 0
    hold_secs: list[float] = []
    ratios: list[float] = []
    s1_hits = 0
    matched = 0
    bar_secs_seen: list[float] = []

    for p in closed:
        df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
        if df is None or df.empty:
            continue
        matched += 1
        b_sec = infer_bar_interval_sec(df)
        b_ms = max(1_000, int(round(b_sec * 1000.0)))
        bar_secs_seen.append(b_sec)

        hold_s = (
            float(p.hold_duration_sec)
            if p.hold_duration_sec is not None
            else max(0.0, (int(p.close_ts_ms or p.open_ts_ms) - int(p.open_ts_ms)) / 1000.0)
        )
        hold_secs.append(hold_s)
        if (int(p.open_ts_ms) // b_ms) == (int(p.close_ts_ms or p.open_ts_ms) // b_ms):
            same_bar_hits += 1
        if hold_s < b_sec:
            sub_bar_hits += 1
        if hold_s < 60.0:
            sub_60s_hits += 1
        ratios.append(hold_s / max(b_sec, 1e-6))

        has_p_1s = False
        if bundle.market_1s:
            for key_cand in (p.native_position_id, p.round_trip_id, p.canonical_symbol, p.raw_symbol):
                if key_cand and key_cand in bundle.market_1s:
                    df1s = bundle.market_1s[key_cand]
                    if df1s is not None and not df1s.empty:
                        has_p_1s = True
                        break
        if has_p_1s:
            s1_hits += 1

    eff_bar_sec = float(np.median(bar_secs_seen)) if bar_secs_seen else med_bar_sec
    s1_cov_ratio = s1_hits / max(1, matched)
    has_1s_cov = bool(matched > 0 and s1_cov_ratio >= 0.50)
    same_bar_share = same_bar_hits / max(1, matched)
    sub_bar_share = sub_bar_hits / max(1, matched)
    pct_hold_lt_60s = sub_60s_hits / max(1, matched)
    median_hold_sec = float(np.median(hold_secs)) if hold_secs else None
    med_ratio = float(np.median(ratios)) if ratios else None

    coarse_bar_sub_bar_hold = bool(
        (not has_1s_cov)
        and matched >= 5
        and eff_bar_sec > 300.0
        and median_hold_sec is not None
        and median_hold_sec >= 90.0
        and pct_hold_lt_60s < 0.10
        and sub_bar_share >= 0.10
    )

    triggered = bool(
        (not has_1s_cov)
        and matched >= 5
        and (same_bar_share >= 0.15 or (med_ratio is not None and med_ratio < 1.5))
    )
    return {
        "triggered": triggered,
        "coarse_bar_sub_bar_hold": coarse_bar_sub_bar_hold,
        "evaluated_positions": matched,
        "excluded_truncated_positions": int(excluded_truncated_positions),
        "bar_interval_sec": round(eff_bar_sec, 2),
        "effective_exec_bar_sec": 1.0 if has_1s_cov else round(eff_bar_sec, 2),
        "median_hold_sec": round(median_hold_sec, 2) if median_hold_sec is not None else None,
        "pct_hold_lt_60s": round(pct_hold_lt_60s, 4),
        "sub_bar_hold_share": round(sub_bar_share, 4),
        "same_bar_roundtrip_share": round(same_bar_share, 4),
        "median_hold_to_bar_ratio": round(med_ratio, 3) if med_ratio is not None else None,
        "has_1s_coverage": has_1s_cov,
        "s1_coverage_ratio": round(s1_cov_ratio, 4),
    }


def _compute_microstructure_spread_capture_gate(
    bundle: LedgerBundle,
    sub_bar: dict[str, Any],
) -> dict[str, Any]:
    """Flag L2/sub-bar microstructure spread-capture bots that cannot be replicated on coarse OHLCV (`v0.3.1`, refined `v0.4.1`)."""
    closed = [
        p
        for p in bundle.positions
        if p.close_ts_ms is not None and p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED")
    ]
    has_1s_cov = bool(sub_bar.get("has_1s_coverage"))
    pct_hold_lt_1bar = float(sub_bar.get("sub_bar_hold_share", 0.0))
    matched = int(sub_bar.get("evaluated_positions", 0))
    eff_bar_sec = float(sub_bar.get("bar_interval_sec", 60.0))
    median_hold_sec = sub_bar.get("median_hold_sec")
    pct_hold_lt_60s = float(sub_bar.get("pct_hold_lt_60s", 0.0))
    is_coarse_bar_mismatch = bool(
        eff_bar_sec > 300.0
        and median_hold_sec is not None
        and float(median_hold_sec) >= 90.0
        and pct_hold_lt_60s < 0.10
    )

    maker_ratios = [float(p.maker_ratio) for p in closed if p.maker_ratio is not None]
    median_maker_ratio = float(np.median(maker_ratios)) if maker_ratios else None
    wins = [p for p in closed if p.net_pnl_quote > 0]
    losses = [p for p in closed if p.net_pnl_quote < 0]
    win_rate = len(wins) / max(1, len(closed)) if closed else 0.0
    payoff_ratio = (
        float(np.mean([p.net_pnl_quote for p in wins])) / max(float(np.mean([abs(p.net_pnl_quote) for p in losses])), 1e-9)
        if (wins and losses)
        else None
    )
    abs_rets_pct = [abs(float(p.return_pct_unlev)) * 100.0 for p in closed if p.return_pct_unlev is not None]
    median_abs_ret_pct = float(np.median(abs_rets_pct)) if abs_rets_pct else None

    # Separate coarse-bar resolution mismatch (e.g. 1h bars with 8h median hold -> COARSE_BAR_SUB_BAR_HOLD)
    # from true sub-minute L2 microstructure (`pct_hold_lt_60s >= 10%` or fine bars <= 5m with sub-bar holds)!
    cond_sub_bar = bool(
        (not has_1s_cov)
        and matched >= 5
        and (not is_coarse_bar_mismatch)
        and (pct_hold_lt_1bar >= 0.10 or pct_hold_lt_60s >= 0.10)
    )
    payoff_micro = (payoff_ratio is not None and payoff_ratio < 0.20) or (win_rate >= 0.98 and not losses)
    cond_mm_scalper = bool(
        (not has_1s_cov)
        and len(closed) >= 10
        and median_maker_ratio is not None
        and median_maker_ratio >= 0.90
        and win_rate >= 0.90
        and payoff_micro
        and median_abs_ret_pct is not None
        and median_abs_ret_pct < 0.20
    )
    triggered = cond_sub_bar or cond_mm_scalper
    reasons: list[str] = []
    if cond_sub_bar:
        reasons.append(f"pct_hold_lt_1bar={pct_hold_lt_1bar:.1%} >= 10% without 1s coverage")
    if cond_mm_scalper:
        payoff_desc = "inf (0-loss)" if payoff_ratio is None else f"{payoff_ratio:.3f}x (<0.20)"
        reasons.append(
            f"maker_ratio={median_maker_ratio:.1%}, win_rate={win_rate:.1%}, "
            f"payoff={payoff_desc}, median_abs_ret={median_abs_ret_pct:.3f}% (<0.20%) without 1s/L2 coverage"
        )
    return {
        "triggered": triggered,
        "sub_bar_trigger": cond_sub_bar,
        "mm_scalper_trigger": cond_mm_scalper,
        "pct_hold_lt_1bar": round(pct_hold_lt_1bar, 4),
        "has_1s_coverage": has_1s_cov,
        "median_maker_ratio": round(median_maker_ratio, 4) if median_maker_ratio is not None else None,
        "win_rate": round(win_rate, 4),
        "payoff_ratio": round(payoff_ratio, 4) if payoff_ratio is not None else None,
        "median_abs_ret_pct": round(median_abs_ret_pct, 4) if median_abs_ret_pct is not None else None,
        "reasons": reasons,
    }


def _collect_symbol_feature_frame(
    bundle: LedgerBundle,
    sym: str,
    raw_symbol: str | None,
    xs_rank_map: dict[str, pd.Series],
    benchmark_dfs: list[tuple[str, pd.DataFrame]],
) -> pd.DataFrame | None:
    """Build enriched causal feature DataFrame for one symbol (shared across observability & entry_tournament)."""
    df = lookup_market_df(bundle.market_ohlcv, sym, raw_symbol)
    if df is None or len(df) < 30:
        return None
    funding_df = lookup_market_df(bundle.market_funding, sym, raw_symbol) if bundle.market_funding else None
    oi_df = lookup_market_df(bundle.market_oi, sym, raw_symbol) if bundle.market_oi else None

    # Gather available MTF frames for this symbol (from bundle.market_ohlcv_mtf)
    mtf_for_sym: dict[str, pd.DataFrame] = {}
    for tf_k, tf_map in (bundle.market_ohlcv_mtf or {}).items():
        hdf = lookup_market_df(tf_map, sym, raw_symbol)
        if hdf is not None and len(hdf) >= 25:
            mtf_for_sym[tf_k] = hdf

    feats = build_causal_features(
        df,
        funding_df=funding_df,
        oi_df=oi_df,
        mtf_dfs=mtf_for_sym or None,
        benchmark_dfs=benchmark_dfs or None,
        symbol=sym,
    )
    if xs_rank_map:
        xs_ser = xs_rank_map.get(sym)
        if xs_ser is None and raw_symbol:
            xs_ser = xs_rank_map.get(raw_symbol)
        feats["xs_rank_ret_60"] = feats["ts_ms"].map(xs_ser).to_numpy(dtype=float) if xs_ser is not None else np.nan
    return feats


def run_observability_ceiling(bundle: LedgerBundle) -> dict[str, Any]:
    """Run globally time-sorted Purged/Embargoed CV observability ceiling separately for LONG and SHORT entries."""
    if not bundle.market_ohlcv:
        return {
            "verdict": "NO_OHLCV_DATA",
            "reason": "No local OHLCV market bars available to evaluate observable feature lift.",
            "long": None,
            "short": None,
            "direction_sleeves": {},
            "sub_bar_blind_spot": {"triggered": False, "excluded_truncated_positions": 0},
            "microstructure_spread_capture_unreplicable": False,
            "microstructure_gate": {"triggered": False},
            "excluded_low_coverage_features": [],
            "warnings": [],
        }

    xs_rank_map = build_cross_sectional_rank_map(bundle.market_ohlcv, lookback_bars=60)
    use_xs = len(xs_rank_map) >= 3

    benchmarks_spec = str(bundle.metadata.get("benchmarks_spec") or "auto")
    bench_syms = select_dev_benchmarks(bundle.market_ohlcv, benchmarks_spec=benchmarks_spec, max_benchmarks=2)
    benchmark_dfs = [(bs, bundle.market_ohlcv[bs]) for bs in bench_syms if bs in bundle.market_ohlcv]

    pos_by_sym: dict[str, list[Any]] = {}
    for p in bundle.positions:
        pos_by_sym.setdefault(p.canonical_symbol, []).append(p)

    # First pass: collect feature DataFrames per traded symbol & align common feature column union (capped <= 45)
    sym_feats: dict[str, tuple[pd.DataFrame, int]] = {}
    col_counts: Counter[str] = Counter()
    bar_steps_ms: list[int] = []
    for sym, sym_pos in pos_by_sym.items():
        df = lookup_market_df(bundle.market_ohlcv, sym, sym_pos[0].raw_symbol)
        if df is None or len(df) < 30:
            continue
        bar_ms = max(1_000, int(round(infer_bar_interval_sec(df) * 1000.0)))
        bar_steps_ms.append(bar_ms)
        feats = _collect_symbol_feature_frame(bundle, sym, sym_pos[0].raw_symbol, xs_rank_map if use_xs else {}, benchmark_dfs)
        if feats is None or feats.empty:
            continue
        sym_feats[sym] = (feats, bar_ms)
        for c in feats.columns:
            if c != "ts_ms":
                col_counts[c] += 1

    # Prioritize core features, then derivative/mark-basis/OI, then XS, then MTF & benchmarks, strictly <= 45!
    ordered_candidates: list[str] = []
    for c in BASE_FEATURE_COLS:
        if c in col_counts:
            ordered_candidates.append(c)
    for c in DERIVATIVE_FEATURE_COLS:
        if c in col_counts and c not in ordered_candidates:
            ordered_candidates.append(c)
    if use_xs and "xs_rank_ret_60" in col_counts:
        ordered_candidates.append("xs_rank_ret_60")
    for c in sorted(col_counts.keys()):
        if c not in ordered_candidates:
            ordered_candidates.append(c)
    active_features = ordered_candidates[:MAX_FEATURE_BUDGET]

    dir_frames: dict[str, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], set[str]]] = {
        "LONG": ([], [], [], set()),
        "SHORT": ([], [], [], set()),
    }
    cond_ts: list[np.ndarray] = []
    cond_X: list[np.ndarray] = []
    cond_y: list[np.ndarray] = []

    # Active ledger window bounds `[w0, w1]` (`< until_ms`) for CV evaluation (`RFC-OBS-WARMUP-WINDOW-04`):
    # ALL rolling features, MTF joins & xs_rank_ret_60 were computed on the FULL OHLCV panel including
    # pre-`since` warmup bars; now filter `y == 0` flat rows strictly to active ledger bounds `[w0, w1]`
    # so zero warmup NaNs occur and pre-`since` bars never collapse Purged-CV folds!
    w0, w1 = bundle.window_ms
    era_sl = bundle.metadata.get("era_slice") or {}
    eff_until_ms = era_sl.get("effective_until_ms")
    if eff_until_ms is not None and w1 > 0:
        w1 = min(w1, int(eff_until_ms) - 1)

    for sym, sym_pos in pos_by_sym.items():
        if sym not in sym_feats:
            continue
        feats, bar_ms = sym_feats[sym]
        ts = feats["ts_ms"].to_numpy(dtype=np.int64)
        # Reindex missing optional columns cleanly to NaN
        X_mat = np.column_stack(
            [
                feats[col].to_numpy(dtype=float) if col in feats.columns else np.full(len(ts), np.nan, dtype=float)
                for col in active_features
            ]
        )
        warmup = min(45, max(5, len(ts) // 6))
        if w0 > 0 and w1 >= w0:
            active_win_mask = (ts >= int(w0)) & (ts <= int(w1))
            if eff_until_ms is not None:
                active_win_mask &= ts < int(eff_until_ms)
        else:
            active_win_mask = np.ones(len(ts), dtype=bool)

        for d_name in ("LONG", "SHORT"):
            d_pos = [p for p in sym_pos if p.direction == d_name]
            if not d_pos:
                continue
            y = np.zeros(len(ts), dtype=int)
            in_pos_mask = np.zeros(len(ts), dtype=bool)
            for p in d_pos:
                idx_in = int(np.searchsorted(ts, p.open_ts_ms, side="right")) - 1
                if 0 <= idx_in < len(ts):
                    y[idx_in] = 1
                end_ts = p.close_ts_ms or (p.open_ts_ms + bar_ms)
                idx_out = int(np.searchsorted(ts, end_ts, side="right")) - 1
                if idx_in + 1 <= idx_out < len(ts):
                    in_pos_mask[idx_in + 1 : idx_out + 1] = True

            keep = (~in_pos_mask) | (y == 1)
            keep[:warmup] = False
            keep &= active_win_mask | (y == 1)
            if eff_until_ms is not None:
                keep &= ts < int(eff_until_ms)
            if y[keep].sum() >= 1:
                dir_frames[d_name][0].append(ts[keep])
                dir_frames[d_name][1].append(X_mat[keep])
                dir_frames[d_name][2].append(y[keep])
                dir_frames[d_name][3].add(sym)

                pos_idx_c = np.flatnonzero(keep & (y == 1))
                cond_ts.append(ts[pos_idx_c])
                cond_X.append(X_mat[pos_idx_c])
                cond_y.append(np.full(len(pos_idx_c), 1 if d_name == "LONG" else 0, dtype=int))

    med_bar_ms = int(round(float(np.median(bar_steps_ms)))) if bar_steps_ms else 60_000
    closed_holds_ms = [
        int(round(float(p.hold_duration_sec) * 1000.0))
        for p in bundle.positions
        if p.hold_duration_sec is not None and p.hold_duration_sec > 0
    ]
    med_hold_ms = int(round(float(np.median(closed_holds_ms)))) if closed_holds_ms else med_bar_ms

    out: dict[str, Any] = {}
    best_roc = 0.0
    best_pr_lift = 1.0
    best_lift5 = 1.0
    best_fold_consistency = 0.0
    total_fdr = 0
    all_warnings: list[str] = []
    excluded_low_cov_union: dict[str, dict[str, Any]] = {}
    direction_sleeves: dict[str, dict[str, Any]] = {}

    for d_name in ("LONG", "SHORT"):
        tss, xs, ys, d_syms = dir_frames[d_name]
        if not xs:
            out[d_name.lower()] = {"status": "NO_ENTRIES", "sample_pos": 0}
            direction_sleeves[d_name] = {
                "status": "LOW_CONFIDENCE_DISABLED_IN_HARDENED",
                "enabled_in_hardened": False,
                "sample_pos": 0,
                "fdr_significant_features": 0,
                "effective_roc_auc": 0.0,
            }
            continue
        ts_all = np.concatenate(tss)
        X_all = np.vstack(xs)
        y_all = np.concatenate(ys)
        res = _evaluate_direction_observability(
            ts_all,
            X_all,
            y_all,
            active_features,
            bar_ms=med_bar_ms,
            med_hold_ms=med_hold_ms,
            unique_symbols_count=len(d_syms),
        )
        out[d_name.lower()] = res
        for ex in res.get("excluded_low_coverage_features") or []:
            excluded_low_cov_union.setdefault(ex["feature"], ex)
        for w in res.get("warnings") or []:
            if w not in all_warnings:
                all_warnings.append(w)

        if res.get("status") == "OK":
            eff_roc = float(res["effective_roc_auc"])
            best_roc = max(best_roc, eff_roc)
            best_pr_lift = max(best_pr_lift, float(res["pr_lift"]))
            best_lift5 = max(best_lift5, float(res["lift_at_5pct"]))
            fc = res["positive_lift_folds"] / max(1, res["valid_folds"])
            best_fold_consistency = max(best_fold_consistency, fc)
            total_fdr += int(res["fdr_significant_features"])
            sleeve_ok = bool(
                int(res["sample_pos"]) >= 15
                and int(res["fdr_significant_features"]) >= 2
                and eff_roc >= 0.58
            )
            direction_sleeves[d_name] = {
                "status": "OBSERVABLE_ACTIVE" if sleeve_ok else "LOW_CONFIDENCE_DISABLED_IN_HARDENED",
                "enabled_in_hardened": sleeve_ok,
                "sample_pos": int(res["sample_pos"]),
                "fdr_significant_features": int(res["fdr_significant_features"]),
                "effective_roc_auc": round(eff_roc, 4),
            }
        else:
            direction_sleeves[d_name] = {
                "status": "LOW_CONFIDENCE_DISABLED_IN_HARDENED",
                "enabled_in_hardened": False,
                "sample_pos": int(res.get("sample_pos", 0)),
                "fdr_significant_features": 0,
                "effective_roc_auc": 0.0,
            }

    # Conditional LONG vs SHORT classifier on entry timestamps when both directions have >= 10 entries
    cond_dir_res: dict[str, Any] | None = None
    if cond_y:
        cy = np.concatenate(cond_y)
        n_l = int((cy == 1).sum())
        n_s = int((cy == 0).sum())
        if n_l >= 10 and n_s >= 10:
            cts = np.concatenate(cond_ts)
            cX = np.vstack(cond_X)
            ord_c = np.argsort(cts, kind="mergesort")
            cts, cX, cy = cts[ord_c], cX[ord_c], cy[ord_c]
            kept_c = [j for j in range(cX.shape[1]) if np.isfinite(cX[:, j]).mean() >= 0.50]
            if kept_c:
                span_c = max(med_bar_ms, int(cts[-1] - cts[0]))
                p_c = min(max(2 * med_hold_ms, 2 * med_bar_ms), max(med_bar_ms, int(0.10 * span_c)))
                c_oof, c_vf, _, c_frocs = _run_time_purged_cv_logreg(
                    cts, cX[:, kept_c], cy, k=min(5, max(2, min(n_l, n_s) // 4)), purge_ms=p_c, embargo_ms=p_c
                )
                c_ok = ~np.isnan(c_oof)
                if c_ok.sum() >= 12 and len(np.unique(cy[c_ok])) == 2 and c_frocs:
                    c_pooled = float(roc_auc_score(cy[c_ok], c_oof[c_ok]))
                    c_mfold = float(np.mean(c_frocs))
                    cond_dir_res = {
                        "status": "OK",
                        "sample_long": n_l,
                        "sample_short": n_s,
                        "valid_folds": c_vf,
                        "pooled_roc_auc": round(c_pooled, 4),
                        "mean_fold_roc_auc": round(c_mfold, 4),
                        "effective_roc_auc": round(min(c_pooled, c_mfold), 4),
                    }

    if best_roc == 0.0:
        verdict = "INSUFFICIENT_OBSERVABLE_SAMPLES"
        dir_statuses = [str((out.get(s) or {}).get("status") or "") for s in ("long", "short")]
        max_pos = max(int((out.get(s) or {}).get("sample_pos") or 0) for s in ("long", "short"))
        if "INSUFFICIENT_OOF_FOLDS" in dir_statuses and max_pos >= 8:
            reason = (
                f"Insufficient purged-CV OOF folds under long hold-time purge "
                f"(up to {max_pos} matched entries per direction, but hold-calibrated purge/embargo left insufficient valid OOF folds)."
            )
        elif max_pos >= 8:
            reason = (
                f"Insufficient flat out-of-position background bars or purged-CV OOF folds inside the active ledger window "
                f"(up to {max_pos} matched entries per direction, continuously in-position or too few flat bars)."
            )
        else:
            reason = "Fewer than 8 matched entry bars per direction with overlapping OHLCV coverage."
    elif best_roc >= 0.65 and (best_pr_lift >= 3.0 or best_lift5 >= 3.5) and best_fold_consistency >= 0.60:
        verdict = "OBSERVABLE"
        reason = (
            f"Strong causal separation (effective ROC-AUC={best_roc:.3f}, PR-Lift={best_pr_lift:.2f}x, "
            f"Lift@5%={best_lift5:.2f}x, fold consistency={best_fold_consistency:.0%}, FDR hits={total_fdr})."
        )
    elif best_roc >= 0.58 and (best_pr_lift >= 2.0 or best_lift5 >= 2.5):
        verdict = "WEAK_OBSERVABILITY"
        reason = (
            f"Moderate observable signal (effective ROC-AUC={best_roc:.3f}, PR-Lift={best_pr_lift:.2f}x, "
            f"Lift@5%={best_lift5:.2f}x); suitable for regime filters, not blind full automation."
        )
    else:
        verdict = "UNOBSERVABLE_DO_NOT_AUTOMATE"
        reason = (
            f"Observable OHLCV/funding features fail to separate entries from flat bars "
            f"(effective ROC-AUC={best_roc:.3f}, PR-Lift={best_pr_lift:.2f}x, Lift@5%={best_lift5:.2f}x, FDR hits={total_fdr})."
        )

    # Nyquist Sub-Bar Execution Blind-Spot Gate (`XM-V03-04`, 1s-coverage-aware!)
    sub_bar = _compute_sub_bar_blind_spot(bundle, med_bar_ms / 1000.0)
    if sub_bar.get("coarse_bar_sub_bar_hold"):
        if "COARSE_BAR_SUB_BAR_HOLD" not in all_warnings:
            all_warnings.append("COARSE_BAR_SUB_BAR_HOLD")
    if sub_bar["triggered"]:
        if "SUB_BAR_EXECUTION_BLIND_SPOT" not in all_warnings:
            all_warnings.append("SUB_BAR_EXECUTION_BLIND_SPOT")
        if verdict == "OBSERVABLE":
            verdict = "OBSERVABLE_ENTRY_SUB_BAR_EXECUTION"
            reason = (
                f"{reason} Downgraded due to SUB_BAR_EXECUTION_BLIND_SPOT "
                f"({sub_bar['same_bar_roundtrip_share']:.1%} same-bar round-trips, "
                f"median hold/bar={sub_bar['median_hold_to_bar_ratio']}x without 1s coverage)."
            )

    # Microstructure / L2 Spread-Capture Unobservability Gate (`v0.3.1`, 1s-coverage-aware!)
    mm_gate = _compute_microstructure_spread_capture_gate(bundle, sub_bar)
    if mm_gate["triggered"]:
        if "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" not in all_warnings:
            all_warnings.append("MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE")

    return {
        "verdict": verdict,
        "reason": reason,
        "best_roc_auc": round(best_roc, 4),
        "best_pr_lift": round(best_pr_lift, 3),
        "best_lift_at_5pct": round(best_lift5, 3),
        "total_fdr_features": total_fdr,
        "cross_sectional_features_enabled": use_xs,
        "benchmarks_selected": bench_syms,
        "active_features_count": len(active_features),
        "excluded_low_coverage_features": list(excluded_low_cov_union.values()),
        "direction_sleeves": direction_sleeves,
        "conditional_direction_classifier": cond_dir_res,
        "sub_bar_blind_spot": sub_bar,
        "microstructure_spread_capture_unreplicable": bool(mm_gate["triggered"]),
        "microstructure_gate": mm_gate,
        "warnings": all_warnings,
        "long": out["long"],
        "short": out["short"],
    }
