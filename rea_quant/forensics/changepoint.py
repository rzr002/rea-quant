"""Exact O(N*D) Multivariate BIC 1-Changepoint Detector (strictly behavioral, zero PnL-peeking)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from rea_quant.schema import CanonicalPosition


def detect_structural_changepoint(
    positions: list[CanonicalPosition],
    until_ms: int | None = None,
    min_seg_n: int = 25,
) -> dict[str, Any]:
    """Locate the optimal single structural strategy changepoint via exact O(N*D) prefix-sum BIC.

    Governance invariants:
    - Strictly ZERO PnL, return, or win/loss columns enter the multivariate feature matrix `Z`.
    - `trailing_universe_novelty` uses strictly trailing Laplace-smoothed symbol rarity (zero leading lookahead).
    - Closed positions are filtered strictly to `open_ts_ms < until_ms` when `until_ms` is supplied.
    - Returns all legacy v0.2 `structural_regime_shift` keys alongside v0.3 BIC diagnostics.
    """
    closed = sorted(
        [
            p
            for p in positions
            if p.close_ts_ms is not None
            and p.open_ts_ms > 0
            and (until_ms is None or p.open_ts_ms < until_ms)
        ],
        key=lambda p: p.open_ts_ms,
    )
    n = len(closed)
    if n < 40:
        return {
            "detected": False,
            "reason": "insufficient_positions",
            "sample_n": n,
        }

    min_seg = min(min_seg_n, max(15, n // 5)) if n < 60 else max(min_seg_n, int(0.10 * n))
    min_seg = min(min_seg, max(10, n // 2 - 1))

    # Build strictly non-PnL behavioral feature matrix Z (N x D)
    log_notional = np.array([math.log1p(max(float(p.peak_notional_usd), 0.0)) for p in closed], dtype=float)
    is_long = np.array([1.0 if p.direction == "LONG" else 0.0 for p in closed], dtype=float)
    log_hold = np.array([math.log1p(max(float(p.hold_duration_sec or 0.0), 0.0)) for p in closed], dtype=float)
    close_clock = np.array(
        [1.0 if ((p.close_ts_ms or 0) % 3_600_000) <= 300_000 else 0.0 for p in closed],
        dtype=float,
    )

    # Strictly trailing Laplace-smoothed symbol rarity: zero leading-window lookahead!
    seen_counts: Counter[str] = Counter()
    trailing_novelty = np.zeros(n, dtype=float)
    for i, p in enumerate(closed):
        sym = p.canonical_symbol
        prior_cnt = seen_counts[sym]
        n_uniq_prior = len(seen_counts)
        # Trailing frequency among strictly prior trades (0..i-1) with Laplace smoothing
        trailing_freq = (prior_cnt + 1.0) / float(i + max(2, n_uniq_prior + 1))
        trailing_novelty[i] = 1.0 - trailing_freq
        seen_counts[sym] += 1

    cand_cols: list[tuple[str, np.ndarray]] = [
        ("log_notional", log_notional),
        ("is_long", is_long),
        ("log_hold_sec", log_hold),
        ("trailing_universe_novelty", trailing_novelty),
        ("close_hourly_clock", close_clock),
    ]

    # Include 1x leverage indicator only when leverage metadata is populated across >= 20 trades
    lev_vals = [p.leverage for p in closed if p.leverage is not None]
    if len(lev_vals) >= 20:
        lev_1x = np.array([1.0 if (p.leverage is not None and p.leverage <= 1.01) else 0.0 for p in closed], dtype=float)
        cand_cols.append(("lev_1x_flag", lev_1x))

    active_names: list[str] = []
    active_vecs: list[np.ndarray] = []
    for cname, vec in cand_cols:
        sd = float(np.std(vec))
        if sd > 1e-8 and np.isfinite(sd):
            active_names.append(cname)
            active_vecs.append((vec - float(np.mean(vec))) / sd)

    if not active_vecs:
        mid = n // 2
        h1, h2 = closed[:mid], closed[mid:]
        return {
            "detected": False,
            "reason": "zero_behavioral_variance",
            "sample_n": n,
            "split_ts_ms": h2[0].open_ts_ms,
            "optimal_break_idx": mid,
            "optimal_break_ts_ms": h2[0].open_ts_ms,
            "early_half_n": len(h1),
            "late_half_n": len(h2),
            "early_half_pnl_usd": round(sum(p.net_pnl_quote for p in h1), 2),
            "late_half_pnl_usd": round(sum(p.net_pnl_quote for p in h2), 2),
            "median_notional_ratio": 1.0,
            "long_share_delta": 0.0,
            "close_clock_delta": 0.0,
            "hold_duration_ratio": 1.0,
            "universe_jaccard": 1.0,
            "bic_gain": 0.0,
            "variance_explained": 0.0,
            "midpoint_variance_explained": 0.0,
            "triggers": [],
            "features_used": [],
        }

    Z = np.column_stack(active_vecs)
    d_dim = Z.shape[1]

    # Exact O(N * D) prefix-sum multivariate 1-changepoint search
    s1 = np.vstack([np.zeros((1, d_dim), dtype=float), np.cumsum(Z, axis=0)])
    s2 = np.vstack([np.zeros((1, d_dim), dtype=float), np.cumsum(Z * Z, axis=0)])
    sse_full = float(np.sum(s2[n] - (s1[n] ** 2) / float(n)))

    ks = np.arange(min_seg, n - min_seg + 1, dtype=int)
    n1 = ks.astype(float)[:, None]
    n2 = (n - ks).astype(float)[:, None]
    sse1 = np.sum(s2[ks] - (s1[ks] ** 2) / n1, axis=1)
    s1_2 = s1[n] - s1[ks]
    s2_2 = s2[n] - s2[ks]
    sse2 = np.sum(s2_2 - (s1_2 ** 2) / n2, axis=1)
    sse_split = np.maximum(sse1 + sse2, 1e-9)

    var_expl_arr = np.maximum(0.0, 1.0 - sse_split / max(sse_full, 1e-12))
    bic_penalty = float((d_dim + 1) * math.log(n))
    bic_gains = float(n * d_dim) * np.log(max(sse_full, 1e-12) / sse_split) - bic_penalty

    best_pos = int(np.argmax(bic_gains))
    k_star = int(ks[best_pos])
    best_bic = float(bic_gains[best_pos])
    best_var_expl = float(var_expl_arr[best_pos])

    mid_idx = n // 2
    mid_pos = int(np.argmin(np.abs(ks - mid_idx)))
    mid_var_expl = float(var_expl_arr[mid_pos])

    seg1 = closed[:k_star]
    seg2 = closed[k_star:]

    ntl1 = float(np.median([p.peak_notional_usd for p in seg1 if p.peak_notional_usd > 0] or [1.0]))
    ntl2 = float(np.median([p.peak_notional_usd for p in seg2 if p.peak_notional_usd > 0] or [1.0]))
    ntl_ratio = max(ntl1, ntl2) / max(min(ntl1, ntl2), 1e-6)

    long1 = sum(1 for p in seg1 if p.direction == "LONG") / len(seg1)
    long2 = sum(1 for p in seg2 if p.direction == "LONG") / len(seg2)
    d_long = abs(long2 - long1)

    c1 = sum(1 for p in seg1 if ((p.close_ts_ms or 0) % 3_600_000) <= 300_000) / len(seg1)
    c2 = sum(1 for p in seg2 if ((p.close_ts_ms or 0) % 3_600_000) <= 300_000) / len(seg2)
    d_clock = abs(c2 - c1)

    h1_vals = [float(p.hold_duration_sec) for p in seg1 if p.hold_duration_sec is not None and p.hold_duration_sec > 0]
    h2_vals = [float(p.hold_duration_sec) for p in seg2 if p.hold_duration_sec is not None and p.hold_duration_sec > 0]
    hold1 = float(np.median(h1_vals)) if h1_vals else 60.0
    hold2 = float(np.median(h2_vals)) if h2_vals else 60.0
    hold_ratio = max(hold1, hold2) / max(min(hold1, hold2), 1e-6)

    lev1 = [p.leverage for p in seg1 if p.leverage is not None]
    lev2 = [p.leverage for p in seg2 if p.leverage is not None]
    lev1x_shift = (
        abs((sum(1 for x in lev2 if x <= 1.01) / len(lev2)) - (sum(1 for x in lev1 if x <= 1.01) / len(lev1)))
        if (len(lev1) >= 10 and len(lev2) >= 10)
        else 0.0
    )

    syms1 = {p.canonical_symbol for p in seg1}
    syms2 = {p.canonical_symbol for p in seg2}
    union_syms = syms1 | syms2
    universe_jaccard = len(syms1 & syms2) / max(1, len(union_syms))

    triggers: list[str] = []
    if ntl_ratio >= 2.5:
        triggers.append(f"median_notional_jump={ntl_ratio:.1f}x (${ntl1:,.0f} -> ${ntl2:,.0f})")
    if d_long >= 0.25:
        triggers.append(f"long_share_shift={long1:.0%}->{long2:.0%}")
    if d_clock >= 0.25:
        triggers.append(f"close_hourly_clock_shift={c1:.0%}->{c2:.0%}")
    if hold_ratio >= 3.0:
        triggers.append(f"median_hold_shift={hold_ratio:.1f}x ({hold1:.0f}s -> {hold2:.0f}s)")
    if lev1x_shift >= 0.30:
        triggers.append(f"lev1x_share_shift={lev1x_shift:.0%}")
    if len(union_syms) >= 4 and universe_jaccard <= 0.50:
        triggers.append(f"universe_jaccard_shift={universe_jaccard:.2f}")

    detected = bool(
        best_bic > 0.0
        and best_var_expl >= 0.06
        and (
            len(triggers) >= 2
            or ntl_ratio >= 3.5
            or d_long >= 0.35
            or hold_ratio >= 4.0
            or (len(union_syms) >= 4 and universe_jaccard <= 0.40)
            or (len(triggers) >= 1 and best_bic >= 35.0)
        )
    )

    break_ts = int(seg2[0].open_ts_ms)
    return {
        "detected": detected,
        "sample_n": n,
        "split_ts_ms": break_ts,
        "optimal_break_idx": k_star,
        "optimal_break_ts_ms": break_ts,
        "early_half_n": len(seg1),
        "late_half_n": len(seg2),
        # Informational post-detection PnL reporting ONLY (never used in Z or break selection!)
        "early_half_pnl_usd": round(sum(p.net_pnl_quote for p in seg1), 2),
        "late_half_pnl_usd": round(sum(p.net_pnl_quote for p in seg2), 2),
        "median_notional_ratio": round(ntl_ratio, 2),
        "long_share_delta": round(d_long, 4),
        "close_clock_delta": round(d_clock, 4),
        "hold_duration_ratio": round(hold_ratio, 2),
        "universe_jaccard": round(universe_jaccard, 4),
        "bic_gain": round(best_bic, 2),
        "variance_explained": round(best_var_expl, 4),
        "midpoint_variance_explained": round(mid_var_expl, 4),
        "triggers": triggers,
        "features_used": active_names,
    }
