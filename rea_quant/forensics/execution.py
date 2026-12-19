"""Deterministic execution forensics across all systematic strategy archetypes."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rea_quant.forensics.changepoint import detect_structural_changepoint
from rea_quant.ingest.market_data import infer_bar_interval_sec, lookup_market_df
from rea_quant.ingest.reconstruct import (
    PROTOCOL_INCOME_TYPES,
    aggregate_fills_to_logical_orders,
)
from rea_quant.schema import CanonicalFill, CanonicalPosition, LedgerBundle


def _infer_tick_from_prices(prices: list[float]) -> float | None:
    """Infer minimal quote tick size from decimal precision of observed prices."""
    if not prices:
        return None
    min_exp = 0
    for p in prices:
        s = f"{p:.10f}".rstrip("0").rstrip(".")
        if "." in s:
            min_exp = max(min_exp, len(s.split(".")[1]))
    return 10.0 ** (-min_exp) if min_exp > 0 else 1.0


def _rayleigh_circular_test(ts_arr: np.ndarray, period_ms: int) -> tuple[float, float, float, float]:
    """Circular Rayleigh uniformity test on `ts_arr mod period_ms`.

    Returns `(R, p_value, mean_phase_frac, hit_rate_within_15m_or_5pct)`.
    """
    n = len(ts_arr)
    if n < 8:
        return 0.0, 1.0, 0.0, 0.0
    phases = (ts_arr % period_ms) / float(period_ms)
    angles = 2.0 * np.pi * phases
    c_mean = float(np.mean(np.cos(angles)))
    s_mean = float(np.mean(np.sin(angles)))
    R = math.hypot(c_mean, s_mean)
    # Standard Rayleigh large-sample approximation with small-N correction
    z = n * (R**2)
    p_val = math.exp(-z) if z < 700 else 0.0
    mean_angle = math.atan2(s_mean, c_mean) % (2.0 * math.pi)
    mean_phase_frac = mean_angle / (2.0 * math.pi)
    # Circular distance to dominant phase within ±15m (for 24h) or ±5% of period
    half_tol = min(0.05, 900_000.0 / period_ms) if period_ms >= 3_600_000 else 0.05
    circ_dist = np.abs(((phases - mean_phase_frac + 0.5) % 1.0) - 0.5)
    hit_rate = float(np.mean(circ_dist <= half_tol))
    return R, p_val, mean_phase_frac, hit_rate


def _clock_regularity_forensics(
    positions: list[CanonicalPosition],
    fills: list[CanonicalFill],
) -> dict[str, Any]:
    """Detect bar-boundary clocks, arbitrary-phase UTC crons (Rayleigh), close-bar clocks & REST bursts."""
    ts_list = [p.open_ts_ms for p in positions if p.open_ts_ms > 0]
    if not ts_list:
        ts_list = [f.timestamp_ms for f in fills if f.timestamp_ms > 0]

    # Logical-order 24h UTC Rayleigh phase concentration (catches off-:00 daily crons even across few long-lived positions)
    logical_orders = aggregate_fills_to_logical_orders(fills) if fills else []
    lo_ts = [
        int(o.order_time_ms if o.order_time_ms is not None else o.t_start_ms)
        for o in logical_orders
        if (o.order_time_ms if o.order_time_ms is not None else o.t_start_ms) > 0
    ]
    if not lo_ts:
        if fills:
            lo_ts = [int(f.timestamp_ms) for f in fills if f.timestamp_ms > 0]
        else:
            lo_ts = list(ts_list)
    lo_count = len(lo_ts)
    lo_distinct_days = len({int(t) // 86_400_000 for t in lo_ts})
    lo_ray_R, lo_ray_p, lo_phase_frac, lo_hit = (
        _rayleigh_circular_test(np.array(lo_ts, dtype=np.int64), 86_400_000)
        if lo_count >= 12
        else (0.0, 1.0, 0.0, 0.0)
    )
    lo_phase_hr = round(lo_phase_frac * 24.0, 3) if lo_count >= 12 else None
    pos_distinct_days = len({int(t) // 86_400_000 for t in ts_list})

    if len(ts_list) < 8:
        lo_clock = min(0.98, lo_ray_R) if (lo_count >= 30 and lo_ray_R >= 0.85 and lo_ray_p < 1e-10 and lo_distinct_days >= 10) else 0.0
        return {
            "sample_n": len(ts_list),
            "position_distinct_utc_days": pos_distinct_days,
            "strongest_period": None,
            "boundary_hit_rate": 0.0,
            "boundary_lift": 1.0,
            "boundary_p_value": 1.0,
            "boundary_distinct_boundaries": 0,
            "tied_order_ms_share": 0.0,
            "rest_api_burst_share": 0.0,
            "same_sec_order_burst_share": 0.0,
            "rayleigh_best_period": None,
            "rayleigh_R": 0.0,
            "rayleigh_p": 1.0,
            "logical_order_count": lo_count,
            "logical_order_distinct_utc_days": lo_distinct_days,
            "logical_order_rayleigh_R": round(lo_ray_R, 4),
            "logical_order_rayleigh_p": float(lo_ray_p),
            "logical_order_dominant_utc_phase_hour": lo_phase_hr,
            "logical_order_phase_hit_rate": round(lo_hit, 4),
            "close_hourly_post_boundary_rate": 0.0,
            "close_hourly_lift": 1.0,
            "clock_score": round(lo_clock, 4),
        }

    arr = np.array(ts_list, dtype=np.int64)
    n_ts = len(arr)
    results: dict[str, float] = {}
    best_name = None
    best_lift = 1.0
    best_rate = 0.0
    best_pval = 1.0
    best_distinct_boundaries = 0
    for name, period_ms, pre_ms, post_ms in (
        ("1m_boundary", 60_000, 2_000, 2_000),
        ("5m_boundary", 300_000, 5_000, 5_000),
        ("15m_boundary", 900_000, 10_000, 10_000),
        ("1h_boundary", 3_600_000, 30_000, 120_000),
        ("4h_boundary", 14_400_000, 60_000, 120_000),
        ("1d_utc_boundary", 86_400_000, 120_000, 120_000),
    ):
        rem = arr % period_ms
        hit_mask = (rem <= post_ms) | ((period_ms - rem) <= pre_ms)
        hits = int(hit_mask.sum())
        rate = float(hits / n_ts)
        expected = min(0.99, float(pre_ms + post_ms) / float(period_ms))
        lift = rate / max(expected, 1e-6)
        results[name] = round(rate, 4)
        if hits > 0:
            distinct_boundaries = int(len(np.unique((arr[hit_mask] + pre_ms) // period_ms)))
            pval = float(stats.binomtest(hits, n_ts, p=expected, alternative="greater").pvalue)
        else:
            distinct_boundaries = 0
            pval = 1.0
        if rate >= 0.35 and lift >= 4.0 and pval < 1e-3 and distinct_boundaries >= 2 and lift > best_lift:
            best_lift = lift
            best_name = name
            best_rate = rate
            best_pval = pval
            best_distinct_boundaries = distinct_boundaries

    # Arbitrary-phase Circular Rayleigh uniformity test (detects non-midnight UTC daily/4h/1h crons!)
    ray_best_period = None
    ray_best_R = 0.0
    ray_best_p = 1.0
    ray_best_phase_hr = None
    ray_best_hit = 0.0
    if len(arr) >= 12:
        for rname, p_ms in (("1h_phase", 3_600_000), ("4h_phase", 14_400_000), ("24h_utc_phase", 86_400_000)):
            R, pv, phase_frac, hit_r = _rayleigh_circular_test(arr, p_ms)
            if R > ray_best_R and pv < 1e-3:
                ray_best_R = R
                ray_best_p = pv
                ray_best_period = rname
                ray_best_hit = hit_r
                ray_best_phase_hr = round(phase_frac * (p_ms / 3_600_000.0), 3)

    # Close-timestamp hourly post-boundary scan window [0..+300s] (catches hourly bar-close exit loops!)
    close_ts = [p.close_ts_ms for p in positions if p.close_ts_ms is not None and p.close_ts_ms > 0]
    close_hourly_rate = 0.0
    close_hourly_lift = 1.0
    if len(close_ts) >= 15:
        c_arr = np.array(close_ts, dtype=np.int64)
        close_hourly_rate = float(np.mean((c_arr % 3_600_000) <= 300_000))
        close_hourly_lift = close_hourly_rate / (300_000.0 / 3_600_000.0)

    # Logical-order placement cadence: sub-5ms WS batching + 5..300ms sequential REST API ladder bursts
    ord_ts = sorted(o.order_time_ms for o in logical_orders if o.order_time_ms is not None)
    tied_ms_share = 0.0
    rest_api_burst_share = 0.0
    if len(ord_ts) >= 6:
        gaps = [b - a for a, b in zip(ord_ts, ord_ts[1:])]
        tied = sum(1 for g in gaps if g <= 5)
        tied_ms_share = tied / max(1, len(gaps))
        # Sequential REST burst: consecutive gaps in (5ms, 300ms] in runs of >= 2 gaps (>= 3 orders)
        burst_gaps = 0
        run = 0
        for g in gaps:
            if 5 < g <= 300:
                run += 1
            else:
                if run >= 2:
                    burst_gaps += run
                run = 0
        if run >= 2:
            burst_gaps += run
        rest_api_burst_share = burst_gaps / max(1, len(gaps))

    # Same-second distinct-order execution burstiness (for venues without order_time_ms, e.g. on-chain CLOBs)
    same_sec_burst_share = 0.0
    if len(logical_orders) >= 20:
        exec_ts = sorted(o.t_start_ms for o in logical_orders)
        e_gaps = [b - a for a, b in zip(exec_ts, exec_ts[1:])]
        same_sec_burst_share = sum(1 for g in e_gaps if g <= 1000) / max(1, len(e_gaps))

    clock_score = 0.0
    if best_name and best_lift >= 4.0:
        clock_score = max(clock_score, min(1.0, (best_rate - 0.25) / 0.55))
    if ray_best_period and ray_best_R >= 0.45 and ray_best_p < 1e-4:
        clock_score = max(clock_score, min(0.95, ray_best_R))
    if lo_count >= 30 and lo_ray_R >= 0.85 and lo_ray_p < 1e-10 and lo_distinct_days >= 10:
        clock_score = max(clock_score, min(0.98, lo_ray_R))
    if tied_ms_share >= 0.25:
        clock_score = max(clock_score, min(0.85, tied_ms_share))
    if rest_api_burst_share >= 0.30:
        clock_score = max(clock_score, min(0.85, rest_api_burst_share))
    if close_hourly_rate >= 0.35 and close_hourly_lift >= 3.5:
        clock_score = max(clock_score, min(0.80, close_hourly_rate))

    return {
        "sample_n": len(ts_list),
        "position_distinct_utc_days": pos_distinct_days,
        "boundary_rates": results,
        "strongest_period": best_name,
        "boundary_hit_rate": round(best_rate, 4),
        "boundary_lift": round(best_lift, 2),
        "boundary_p_value": float(best_pval),
        "boundary_distinct_boundaries": int(best_distinct_boundaries),
        "rayleigh_best_period": ray_best_period,
        "rayleigh_R": round(ray_best_R, 4),
        "rayleigh_p": float(ray_best_p),
        "dominant_utc_phase_hour": ray_best_phase_hr,
        "phase_hit_rate": round(ray_best_hit, 4),
        "logical_order_count": lo_count,
        "logical_order_distinct_utc_days": lo_distinct_days,
        "logical_order_rayleigh_R": round(lo_ray_R, 4),
        "logical_order_rayleigh_p": float(lo_ray_p),
        "logical_order_dominant_utc_phase_hour": lo_phase_hr,
        "logical_order_phase_hit_rate": round(lo_hit, 4),
        "close_hourly_post_boundary_rate": round(close_hourly_rate, 4),
        "close_hourly_lift": round(close_hourly_lift, 2),
        "tied_order_ms_share": round(tied_ms_share, 4),
        "rest_api_burst_share": round(rest_api_burst_share, 4),
        "same_sec_order_burst_share": round(same_sec_burst_share, 4),
        "clock_score": round(clock_score, 4),
    }


def _portfolio_wave_forensics(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Detect multi-symbol rebalance waves, within-wave equal-weight CV, fixed-K concurrency & correlated sweeps."""
    valid = [p for p in positions if p.open_ts_ms > 0]
    if len(valid) < 6:
        return {
            "multi_symbol_wave_count": 0,
            "multi_symbol_wave_share": 0.0,
            "median_within_wave_notional_cv": None,
            "close_then_open_rotation_share": 0.0,
            "fixed_k_mode": None,
            "fixed_k_active_days": 0,
            "fixed_k_concurrency_purity": 0.0,
            "correlated_group_count": 0,
            "correlated_group_sweep_share": 0.0,
        }

    ordered = sorted(valid, key=lambda p: p.open_ts_ms)
    # Cluster position opens separated by <= 180s into waves
    waves: list[list[CanonicalPosition]] = [[ordered[0]]]
    for p in ordered[1:]:
        if p.open_ts_ms - waves[-1][-1].open_ts_ms <= 180_000:
            waves[-1].append(p)
        else:
            waves.append([p])

    multi_waves = [w for w in waves if len({p.canonical_symbol for p in w}) >= 2]
    multi_pos_n = sum(len(w) for w in multi_waves)
    within_cvs: list[float] = []
    for w in multi_waves:
        ntls = [p.peak_notional_usd for p in w if p.peak_notional_usd > 0]
        if len(ntls) >= 2 and float(np.mean(ntls)) > 1e-9:
            within_cvs.append(float(np.std(ntls) / np.mean(ntls)))

    # Close waves -> Open waves rotation share (close within 30m prior to open wave)
    close_times = sorted(p.close_ts_ms for p in valid if p.close_ts_ms is not None and p.close_ts_ms > 0)
    close_arr = np.array(close_times, dtype=np.int64) if close_times else np.array([], dtype=np.int64)
    rot_hits = 0
    for w in multi_waves:
        t0 = w[0].open_ts_ms
        if len(close_arr) > 0:
            idx = int(np.searchsorted(close_arr, t0, side="right")) - 1
            if idx >= 0 and 0 <= (t0 - int(close_arr[idx])) <= 1_800_000:
                rot_hits += 1

    # Fixed-K daily concurrency purity at 12:00 UTC across active span
    t_min = min(p.open_ts_ms for p in valid)
    t_max = max((p.close_ts_ms or p.open_ts_ms) for p in valid)
    day_start = (t_min // 86_400_000) * 86_400_000 + 43_200_000
    day_end = (t_max // 86_400_000) * 86_400_000 + 43_200_000
    active_counts: list[int] = []
    if day_end >= day_start and (day_end - day_start) // 86_400_000 <= 730:
        cur = day_start
        while cur <= day_end:
            cnt = sum(1 for p in valid if p.open_ts_ms <= cur <= (p.close_ts_ms or t_max))
            if cnt > 0:
                active_counts.append(cnt)
            cur += 86_400_000
    k_mode = None
    k_purity = 0.0
    if len(active_counts) >= 5:
        k_mode, mode_n = Counter(active_counts).most_common(1)[0]
        k_purity = mode_n / len(active_counts)

    # Correlated market_group_id multi-contract sweeps (e.g. prediction market alt lines in same event)
    by_group: dict[str, list[CanonicalPosition]] = defaultdict(list)
    for p in valid:
        if p.market_group_id:
            by_group[p.market_group_id].append(p)
    group_sweeps = 0
    for g_pos in by_group.values():
        if len({p.canonical_symbol for p in g_pos}) >= 2:
            ts_g = sorted(p.open_ts_ms for p in g_pos)
            if any((b - a) <= 60_000 for a, b in zip(ts_g, ts_g[1:])):
                group_sweeps += 1

    return {
        "multi_symbol_wave_count": len(multi_waves),
        "multi_symbol_wave_share": round(multi_pos_n / max(1, len(valid)), 4),
        "median_within_wave_notional_cv": round(float(np.median(within_cvs)), 6) if within_cvs else None,
        "close_then_open_rotation_share": round(rot_hits / max(1, len(multi_waves)), 4) if multi_waves else 0.0,
        "fixed_k_mode": int(k_mode) if k_mode is not None else None,
        "fixed_k_active_days": len(active_counts),
        "fixed_k_concurrency_purity": round(k_purity, 4),
        "correlated_group_count": len(by_group),
        "correlated_group_sweep_share": round(group_sweeps / max(1, len(by_group)), 4) if by_group else 0.0,
    }


def _ladder_and_tick_forensics(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Detect arithmetic/geometric price grids & modulo-10-tick front-running on logical entry orders."""
    multi_batches = 0
    arithmetic_exact = 0
    arithmetic_with_gaps = 0
    geometric_exact = 0
    coarse_tick_walks = 0
    irregular = 0
    one_interval = 0
    front_run_10tick_hits = 0
    front_run_10tick_total = 0
    front_run_exact_2tick = 0
    batch_details: list[dict[str, Any]] = []
    pct_steps: list[float] = []

    for p in positions:
        l_orders = [
            o
            for o in aggregate_fills_to_logical_orders(p.entry_fills)
            if o.order_type == "LIMIT" or o.liquidity_role == "MAKER"
        ]
        if len(l_orders) < 2:
            continue
        l_sorted = sorted(l_orders, key=lambda x: (x.order_time_ms or x.t_start_ms, x.order_key))
        batches: list[list[Any]] = [[l_sorted[0]]]
        for o in l_sorted[1:]:
            prev_t = batches[-1][-1].order_time_ms or batches[-1][-1].t_start_ms
            cur_t = o.order_time_ms or o.t_start_ms
            if cur_t - prev_t > 60_000:
                batches.append([o])
            else:
                batches[-1].append(o)

        for batch in batches:
            raw_px = sorted(o.vwap for o in batch if o.vwap > 0)
            if len(raw_px) < 2:
                continue
            # Collapse near-identical fill prices within relative tolerance <= 1e-5 (0.1 bps) (`RFC-LATTICE-ZERO-STEP-07`)
            px_clusters: list[list[float]] = [[raw_px[0]]]
            for px in raw_px[1:]:
                anchor = px_clusters[-1][0]
                if abs(px - anchor) / max(anchor, 1e-12) <= 1e-5:
                    px_clusters[-1].append(px)
                else:
                    px_clusters.append([px])
            uniq_px = [round(float(np.median(cl)), 10) for cl in px_clusters]
            if len(uniq_px) < 2:
                continue
            multi_batches += 1
            diffs = [round(uniq_px[i + 1] - uniq_px[i], 10) for i in range(len(uniq_px) - 1)]
            rel_diffs = [(uniq_px[i + 1] / uniq_px[i] - 1.0) for i in range(len(uniq_px) - 1)]
            min_step = min(diffs)
            med_px = float(np.median(uniq_px))
            min_step_rel = min_step / max(med_px, 1e-12)
            pct_steps.append(min_step_rel)
            tick = _infer_tick_from_prices(uniq_px)

            # Guard against coarse-tick market walks (e.g. $0.01 prediction market walk 0.46, 0.47, 0.48 within 3s)
            exec_span_ms = max(o.t_end_ms for o in batch) - min(o.t_start_ms for o in batch)
            seq_px = [round(o.vwap, 10) for o in sorted(batch, key=lambda x: x.t_start_ms) if o.vwap > 0]
            is_monotonic_walk = len(seq_px) >= 3 and (
                all(b >= a for a, b in zip(seq_px, seq_px[1:])) or all(b <= a for a, b in zip(seq_px, seq_px[1:]))
            )
            no_resting_lag = all((o.placement_lag_sec is None or o.placement_lag_sec <= 1.0) for o in batch)
            is_coarse_walk = (
                len(uniq_px) >= 3
                and tick is not None
                and min_step <= tick * 1.05
                and (p.asset_class == "prediction" or (tick >= 0.005 and exec_span_ms <= 5_000 and is_monotonic_walk and no_resting_lag))
            )

            if len(uniq_px) == 2:
                one_interval += 1
                kind = "one_interval"
            elif is_coarse_walk:
                coarse_tick_walks += 1
                kind = "coarse_tick_walk"
            elif min_step_rel < 5e-5:
                # Reject degenerate sub-0.5-bps micro-spacing from claiming arithmetic/geometric lattice (`RFC-LATTICE-ZERO-STEP-07`)
                irregular += 1
                kind = "irregular"
            else:
                tol = max(1e-9, min_step * 1e-3)
                med_rel = float(np.median(rel_diffs))
                if all(abs(d - min_step) <= tol for d in diffs):
                    arithmetic_exact += 1
                    kind = "exact_arithmetic"
                else:
                    ratios = [d / min_step for d in diffs]
                    if all(abs(r - round(r)) <= 0.02 and round(r) >= 1 for r in ratios):
                        arithmetic_with_gaps += 1
                        kind = "arithmetic_with_gaps"
                    elif med_rel > 0.0 and (max(rel_diffs) - min(rel_diffs)) <= med_rel * 0.05:
                        geometric_exact += 1
                        kind = "exact_geometric"
                    else:
                        irregular += 1
                        kind = "irregular"

            # Check round-number front-running modulo 10 ticks (only meaningful on fine-tick markets, not $0.01 binary odds)
            if tick and tick > 0 and p.asset_class != "prediction":
                for px in uniq_px:
                    ticks_int = int(round(px / tick))
                    phase = ticks_int % 10
                    front_run_10tick_total += 1
                    if p.direction == "SHORT":
                        if phase in (7, 8, 9):
                            front_run_10tick_hits += 1
                        if phase == 8:
                            front_run_exact_2tick += 1
                    else:
                        if phase in (1, 2, 3):
                            front_run_10tick_hits += 1
                        if phase == 2:
                            front_run_exact_2tick += 1

            batch_details.append(
                {
                    "symbol": p.canonical_symbol,
                    "direction": p.direction,
                    "rungs": len(uniq_px),
                    "min_step": min_step,
                    "kind": kind,
                }
            )

    testable = arithmetic_exact + arithmetic_with_gaps + geometric_exact + irregular + coarse_tick_walks
    lattice_ratio = (arithmetic_exact + arithmetic_with_gaps + geometric_exact) / max(1, testable)
    front_run_rate = front_run_10tick_hits / max(1, front_run_10tick_total)
    exact_2tick_rate = front_run_exact_2tick / max(1, front_run_10tick_total)

    return {
        "multi_rung_batches": multi_batches,
        "testable_3plus_batches": testable,
        "arithmetic_exact": arithmetic_exact,
        "arithmetic_with_gaps": arithmetic_with_gaps,
        "geometric_exact": geometric_exact,
        "coarse_tick_walks": coarse_tick_walks,
        "one_interval": one_interval,
        "irregular": irregular,
        "lattice_conformity_ratio": round(lattice_ratio, 4),
        "median_step_pct": round(float(np.median(pct_steps)) * 100.0, 4) if pct_steps else None,
        "front_run_10tick_hits": front_run_10tick_hits,
        "front_run_10tick_total": front_run_10tick_total,
        "front_run_10tick_rate": round(front_run_rate, 4),
        "front_run_exact_2tick_count": front_run_exact_2tick,
        "front_run_exact_2tick_rate": round(exact_2tick_rate, 4),
        "sample_batches": batch_details[:20],
    }


def _trimmed_cv(vals: list[float]) -> float:
    if len(vals) < 5:
        return 9.9
    arr = np.asarray(vals, dtype=float)
    if len(arr) >= 20:
        lo, hi = np.percentile(arr, [5, 95])
        trimmed = arr[(arr >= lo) & (arr <= hi)]
        if len(trimmed) >= 5:
            arr = trimmed
    mu = float(np.mean(arr))
    return float(np.std(arr) / max(mu, 1e-9)) if mu > 1e-9 else 9.9


def _add_direction_forensics(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Distinguish loser averaging-down from winner pyramiding strictly on chronological logical entry orders."""
    positions_with_adds = 0
    averaging_down_adds = 0
    pyramid_winning_adds = 0
    flat_price_adds = 0

    for p in positions:
        if not p.entry_fills or p.direction not in ("LONG", "SHORT"):
            continue
        l_orders = [
            o
            for o in aggregate_fills_to_logical_orders(p.entry_fills)
            if o.qty > 0 and o.vwap > 0
        ]
        if len(l_orders) < 2:
            continue
        l_orders.sort(key=lambda o: (o.t_start_ms, o.order_key))
        positions_with_adds += 1
        cum_qty = float(l_orders[0].qty)
        cum_val = float(l_orders[0].qty) * float(l_orders[0].vwap)
        for o in l_orders[1:]:
            prior_vwap = cum_val / max(cum_qty, 1e-12)
            vwap = float(o.vwap)
            if p.direction == "LONG":
                if vwap < prior_vwap * (1.0 - 2e-4):
                    averaging_down_adds += 1
                elif vwap > prior_vwap * (1.0 + 2e-4):
                    pyramid_winning_adds += 1
                else:
                    flat_price_adds += 1
            else:
                if vwap > prior_vwap * (1.0 + 2e-4):
                    averaging_down_adds += 1
                elif vwap < prior_vwap * (1.0 - 2e-4):
                    pyramid_winning_adds += 1
                else:
                    flat_price_adds += 1
            cum_qty += float(o.qty)
            cum_val += float(o.qty) * vwap

    directional_adds = averaging_down_adds + pyramid_winning_adds
    avg_down_ratio = (averaging_down_adds / directional_adds) if directional_adds > 0 else 0.0
    pyr_win_ratio = (pyramid_winning_adds / directional_adds) if directional_adds > 0 else 0.0
    return {
        "positions_with_adds": positions_with_adds,
        "averaging_down_adds": averaging_down_adds,
        "pyramid_winning_adds": pyramid_winning_adds,
        "flat_price_adds": flat_price_adds,
        "directional_adds": directional_adds,
        "averaging_down_ratio": round(avg_down_ratio, 4),
        "pyramid_winning_ratio": round(pyr_win_ratio, 4),
    }


def _sizing_law_forensics(
    positions: list[CanonicalPosition],
    bundle: LedgerBundle,
    portfolio_waves: dict[str, Any],
    add_direction_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Identify discrete tiers, constant % equity, margin-normalized sizing, progressive ramps, or inverse-vol budgets."""
    order_notionals: list[float] = []
    order_eq_fracs: list[float] = []
    pos_notionals: list[float] = []
    pos_eq_fracs: list[float] = []
    margin_eq_fracs: list[float] = []
    fixed_base_batches = 0
    total_multi_batches = 0
    linear_ramp_positions = 0
    geom_ramp_positions = 0
    multi_rung_ramp_tested = 0

    for p in positions:
        l_orders = aggregate_fills_to_logical_orders(p.entry_fills) if p.entry_fills else []
        if l_orders:
            for o in l_orders:
                if o.notional_quote > 0:
                    order_notionals.append(o.notional_quote)
                    if p.equity_at_open and p.equity_at_open > 0:
                        order_eq_fracs.append(o.notional_quote / p.equity_at_open)
            # Leverage-normalized rung-0 margin fraction
            if p.leverage and p.leverage > 0 and p.equity_at_open and p.equity_at_open > 0:
                first_ntl = l_orders[0].notional_quote
                if first_ntl > 0:
                    margin_eq_fracs.append(first_ntl / (p.leverage * p.equity_at_open))
            if len(l_orders) >= 3:
                total_multi_batches += 1
                qtys = [o.qty for o in l_orders if o.qty > 0]
                if qtys and (max(qtys) - min(qtys)) / max(np.median(qtys), 1e-12) <= 0.01:
                    fixed_base_batches += 1
            # Progressive rung ramp test on >= 4 distinct price-ordered rungs
            if len(l_orders) >= 4:
                by_px = sorted(l_orders, key=lambda o: o.vwap, reverse=(p.direction == "LONG"))
                r_ntls = [o.notional_quote for o in by_px[:7] if o.notional_quote > 0]
                if len(r_ntls) >= 4 and r_ntls[0] > 0:
                    multi_rung_ramp_tested += 1
                    ratios = np.array([v / r_ntls[0] for v in r_ntls], dtype=float)
                    ks = np.arange(len(ratios), dtype=float)
                    if float(np.std(ratios)) > 0.05 and ratios[-1] > ratios[0] * 1.25:
                        corr_lin = float(np.corrcoef(ks, ratios)[0, 1])
                        corr_log = float(np.corrcoef(ks, np.log(np.maximum(ratios, 1e-6)))[0, 1])
                        if corr_lin >= 0.85 and corr_lin >= corr_log - 0.01:
                            linear_ramp_positions += 1
                        elif corr_log >= 0.88:
                            geom_ramp_positions += 1

        if p.peak_notional_usd > 0:
            pos_notionals.append(p.peak_notional_usd)
            if p.equity_at_open and p.equity_at_open > 0:
                pos_eq_fracs.append(p.peak_notional_usd / p.equity_at_open)

    # Isolate order-level notionals when >= 30 logical orders exist (never dilute with uncovered aggregate positions!)
    if len(order_notionals) >= 30:
        rung_notionals = order_notionals
        eq_fracs = order_eq_fracs
        sizing_basis = "logical_entry_orders"
    elif order_notionals and len(order_notionals) >= len(pos_notionals):
        rung_notionals = order_notionals
        eq_fracs = order_eq_fracs
        sizing_basis = "logical_entry_orders"
    else:
        rung_notionals = pos_notionals
        eq_fracs = pos_eq_fracs
        sizing_basis = "position_peak_notional"

    if not rung_notionals:
        return {
            "sample_n": 0,
            "sizing_basis": sizing_basis,
            "dominant_sizing_law": "unknown",
            "discrete_tier_coverage": 0.0,
            "notional_cv": 9.9,
            "equity_fraction_cv": 9.9,
            "tiers": [],
        }

    # Greedy ±2.5% cluster extraction for discrete USDT budget tiers (e.g. 222, 333, 500, 1000, 5000)
    sorted_vals = sorted(rung_notionals)
    clusters: list[list[float]] = []
    for v in sorted_vals:
        if clusters and abs(v - clusters[-1][0]) / max(clusters[-1][0], 1e-9) <= 0.025:
            clusters[-1].append(v)
        else:
            clusters.append([v])

    sig_tiers = [c for c in clusters if len(c) >= max(3, int(len(rung_notionals) * 0.04))]
    sig_tiers.sort(key=len, reverse=True)
    tier_coverage = sum(len(c) for c in sig_tiers) / len(rung_notionals)
    tier_summaries = [
        {
            "tier_median_usd": round(float(np.median(c)), 2),
            "tier_min_usd": round(float(min(c)), 2),
            "tier_max_usd": round(float(max(c)), 2),
            "count": len(c),
            "share": round(len(c) / len(rung_notionals), 4),
        }
        for c in sig_tiers[:8]
    ]

    eq_cv = float(np.std(eq_fracs) / max(np.mean(eq_fracs), 1e-9)) if len(eq_fracs) >= 5 else 9.9
    robust_eq_cv = _trimmed_cv(eq_fracs)
    ntl_cv = float(np.std(rung_notionals) / max(np.mean(rung_notionals), 1e-9)) if len(rung_notionals) >= 5 else 9.9
    robust_ntl_cv = _trimmed_cv(rung_notionals)
    margin_eq_cv = _trimmed_cv(margin_eq_fracs) if len(margin_eq_fracs) >= 10 else None

    # Inverse-volatility risk-budget sizing test when OHLCV is present
    inv_vol_corr = None
    inv_vol_risk_cv_ratio = None
    inv_vol_n = 0
    if bundle.market_ohlcv:
        log_ntls, log_atrs, risk_budgets, raw_ntls_iv = [], [], [], []
        atr_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for p in positions:
            if p.peak_notional_usd <= 0:
                continue
            df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
            if df is None or len(df) < 20:
                continue
            ckey = p.canonical_symbol
            if ckey not in atr_cache:
                c = df["close"].to_numpy(dtype=float)
                h = df["high"].to_numpy(dtype=float)
                l = df["low"].to_numpy(dtype=float)
                prev_c = np.roll(c, 1)
                prev_c[0] = c[0]
                tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
                atr14 = pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy() / np.maximum(c, 1e-12)
                atr_cache[ckey] = (df["ts_ms"].to_numpy(dtype=np.int64), atr14)
            ts_a, atr_a = atr_cache[ckey]
            idx = int(np.searchsorted(ts_a, p.open_ts_ms, side="right")) - 2
            if 0 <= idx < len(atr_a) and np.isfinite(atr_a[idx]) and atr_a[idx] > 1e-6:
                log_ntls.append(math.log(p.peak_notional_usd))
                log_atrs.append(math.log(float(atr_a[idx])))
                raw_ntls_iv.append(p.peak_notional_usd)
                risk_budgets.append(p.peak_notional_usd * float(atr_a[idx]))
        inv_vol_n = len(log_ntls)
        if inv_vol_n >= 15 and float(np.std(log_ntls)) > 1e-6 and float(np.std(log_atrs)) > 1e-6:
            inv_vol_corr = float(np.corrcoef(log_ntls, log_atrs)[0, 1])
            cv_raw = _trimmed_cv(raw_ntls_iv)
            cv_risk = _trimmed_cv(risk_budgets)
            inv_vol_risk_cv_ratio = (cv_risk / max(cv_raw, 1e-9)) if cv_raw < 9.0 else None

    within_wave_cv = portfolio_waves.get("median_within_wave_notional_cv")
    multi_waves = portfolio_waves.get("multi_symbol_wave_count", 0)
    # Require dividing by equity to strictly reduce dispersion vs raw notional (separates true % equity scaling from fixed $333 rungs!)
    eq_reduces_dispersion = (robust_eq_cv < robust_ntl_cv * 0.75) and (robust_ntl_cv > 0.03)
    is_strong_equal_weight_eq = (
        (within_wave_cv is not None and within_wave_cv <= 0.02 and multi_waves >= 5 and robust_eq_cv <= 0.15 and eq_reduces_dispersion)
        or (robust_eq_cv <= 0.12 and len(eq_fracs) >= 10 and eq_reduces_dispersion)
    )
    progressive_ramp_law = None
    if linear_ramp_positions >= 5:
        progressive_ramp_law = "progressive_linear_ramp"
    elif geom_ramp_positions >= 5:
        progressive_ramp_law = "progressive_geometric_martingale"
    if (
        progressive_ramp_law in ("progressive_geometric_martingale", "progressive_linear_ramp")
        and add_direction_audit is not None
        and int(add_direction_audit.get("directional_adds") or 0) >= 5
        and float(add_direction_audit.get("pyramid_winning_ratio") or 0.0) >= 0.60
    ):
        progressive_ramp_law = "winner_pyramiding_scale_in"

    if is_strong_equal_weight_eq:
        dominant = "constant_equity_fraction"
    elif tier_coverage >= 0.55:
        dominant = "discrete_notional_tiers"
    elif margin_eq_cv is not None and margin_eq_cv <= 0.22:
        dominant = "constant_margin_equity_fraction"
    elif progressive_ramp_law is not None:
        dominant = progressive_ramp_law
    elif robust_eq_cv <= 0.16 or eq_cv <= 0.18:
        dominant = "constant_equity_fraction"
    elif robust_ntl_cv <= 0.16 or ntl_cv <= 0.18:
        dominant = "constant_notional"
    elif inv_vol_corr is not None and inv_vol_corr <= -0.35 and (inv_vol_risk_cv_ratio or 1.0) <= 0.88:
        dominant = "inverse_volatility_risk_budget"
    elif total_multi_batches >= 2 and fixed_base_batches / max(1, total_multi_batches) >= 0.4:
        dominant = "fixed_base_quantity_batches"
    else:
        dominant = "variable_or_volatility_scaled"

    return {
        "sample_n": len(rung_notionals),
        "sizing_basis": sizing_basis,
        "dominant_sizing_law": dominant,
        "median_rung_usd": round(float(np.median(rung_notionals)), 2),
        "median_equity_fraction_pct": round(float(np.median(eq_fracs)) * 100.0, 4) if eq_fracs else None,
        "notional_cv": round(ntl_cv, 4),
        "robust_notional_cv": round(robust_ntl_cv, 4),
        "equity_fraction_cv": round(eq_cv, 4),
        "robust_equity_fraction_cv": round(robust_eq_cv, 4),
        "margin_equity_fraction_cv": round(margin_eq_cv, 4) if margin_eq_cv is not None else None,
        "median_rung0_margin_eq_pct": round(float(np.median(margin_eq_fracs)) * 100.0, 4) if margin_eq_fracs else None,
        "progressive_ramp_law": progressive_ramp_law,
        "progressive_ramp_positions": linear_ramp_positions + geom_ramp_positions,
        "inverse_vol_corr": round(inv_vol_corr, 4) if inv_vol_corr is not None else None,
        "inverse_vol_risk_cv_ratio": round(inv_vol_risk_cv_ratio, 4) if inv_vol_risk_cv_ratio is not None else None,
        "discrete_tier_coverage": round(tier_coverage, 4),
        "fixed_base_batches": fixed_base_batches,
        "tiers": tier_summaries,
    }


def _twap_slicing_forensics(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Detect programmatic exit slicing on logical exit orders (partial fills of 1 oid != TWAP clips!)."""
    total_close_rows = 0
    market_close_rows = 0
    limit_close_rows = 0
    positions_with_equal_runs = 0
    div10_matches = 0
    eligible_pure_market = 0
    adjacent_gaps_sec: list[float] = []
    clip_counts: list[int] = []

    for p in positions:
        x_fills = p.exit_fills
        if not x_fills:
            continue
        x_orders = aggregate_fills_to_logical_orders(x_fills, gap_ms=1000)
        total_close_rows += len(x_orders)
        m_orders = [o for o in x_orders if o.order_type == "MARKET" or o.liquidity_role == "TAKER"]
        l_orders = [o for o in x_orders if o.order_type == "LIMIT" or o.liquidity_role == "MAKER"]
        market_close_rows += len(m_orders)
        limit_close_rows += len(l_orders)

        if len(m_orders) >= 3:
            clip_counts.append(len(m_orders))
            qtys = [o.qty for o in m_orders]
            has_run = False
            run_len = 1
            for a, b in zip(qtys, qtys[1:]):
                if abs(b - a) <= max(1e-9, abs(a) * 1e-4):
                    run_len += 1
                    if run_len >= 3:
                        has_run = True
                else:
                    run_len = 1
            if has_run:
                positions_with_equal_runs += 1

            if len(l_orders) == 0 and len(m_orders) >= 5:
                eligible_pure_market += 1
                tot_q = sum(qtys)
                mode_q = Counter(round(q, 8) for q in qtys).most_common(1)[0][0]
                if (
                    mode_q > 0
                    and 8 <= round(tot_q / mode_q) <= 12
                    and sum(1 for q in qtys if abs(q - mode_q) <= mode_q * 1e-3) >= 4
                ):
                    div10_matches += 1

            for a, b in zip(m_orders, m_orders[1:]):
                gap = (b.t_start_ms - a.t_start_ms) / 1000.0
                if 0.0 <= gap <= 600.0:
                    adjacent_gaps_sec.append(gap)

    return {
        "total_close_rows": total_close_rows,
        "market_close_rows": market_close_rows,
        "limit_close_rows": limit_close_rows,
        "market_close_share": round(market_close_rows / max(1, total_close_rows), 4),
        "positions_with_3plus_equal_market_clips": positions_with_equal_runs,
        "div10_twap_matches": div10_matches,
        "eligible_pure_market_multi": eligible_pure_market,
        "median_clips_when_sliced": round(float(np.median(clip_counts)), 1) if clip_counts else None,
        "median_adjacent_market_gap_sec": round(float(np.median(adjacent_gaps_sec)), 4) if adjacent_gaps_sec else None,
        "iqr_adjacent_market_gap_sec": (
            [round(float(np.percentile(adjacent_gaps_sec, 25)), 4), round(float(np.percentile(adjacent_gaps_sec, 75)), 4)]
            if adjacent_gaps_sec
            else None
        ),
    }


def _structural_regime_shift_forensics(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Detect major structural strategy shifts via exact O(N*D) Multivariate BIC 1-changepoint detector."""
    return detect_structural_changepoint(positions)


def _sibling_account_forensics(
    positions: list[CanonicalPosition],
    sibling_positions: list[CanonicalPosition],
    sibling_name: str | None,
    max_gap_ms: int = 10_000,
) -> dict[str, Any]:
    """1-to-1 match positions against a sibling portfolio on `(symbol, direction, |Δopen_ts| <= 10s)`."""
    if not sibling_positions:
        return {"available": False}

    used_sib: set[int] = set()
    matched_main_idx: set[int] = set()
    same_ms_count = 0
    notional_ratios: list[float] = []
    cost_diffs_bps: list[float] = []

    sib_by_key: dict[tuple[str, str], list[tuple[int, CanonicalPosition]]] = defaultdict(list)
    for j, sp in enumerate(sibling_positions):
        sib_by_key[(sp.canonical_symbol, sp.direction)].append((j, sp))

    for i, p in enumerate(positions):
        best_j = None
        best_dt = max_gap_ms + 1
        for j, sp in sib_by_key.get((p.canonical_symbol, p.direction), []):
            if j in used_sib:
                continue
            dt = abs(p.open_ts_ms - sp.open_ts_ms)
            if dt <= max_gap_ms and dt < best_dt:
                best_dt = dt
                best_j = j
        if best_j is not None:
            used_sib.add(best_j)
            matched_main_idx.add(i)
            sp = sibling_positions[best_j]
            if best_dt == 0:
                same_ms_count += 1
            if sp.peak_notional_usd > 0 and p.peak_notional_usd > 0:
                notional_ratios.append(p.peak_notional_usd / sp.peak_notional_usd)
            if sp.avg_entry_price > 0 and p.avg_entry_price > 0:
                cost_diffs_bps.append(abs(p.avg_entry_price - sp.avg_entry_price) / sp.avg_entry_price * 10000.0)

    total_pnl = sum(p.net_pnl_quote for p in positions)
    matched_pnl = sum(positions[i].net_pnl_quote for i in matched_main_idx)
    unmatched_pnl = total_pnl - matched_pnl
    return {
        "available": True,
        "sibling_name": sibling_name or "sibling",
        "matched_pairs": len(matched_main_idx),
        "same_millisecond_pairs": same_ms_count,
        "main_match_rate": round(len(matched_main_idx) / max(1, len(positions)), 4),
        "sibling_match_rate": round(len(used_sib) / max(1, len(sibling_positions)), 4),
        "matched_pnl_usd": round(matched_pnl, 2),
        "unmatched_pnl_usd": round(unmatched_pnl, 2),
        "matched_pnl_share": round(matched_pnl / total_pnl, 4) if abs(total_pnl) > 1e-6 else None,
        "median_notional_ratio": round(float(np.median(notional_ratios)), 4) if notional_ratios else None,
        "median_entry_cost_diff_bps": round(float(np.median(cost_diffs_bps)), 2) if cost_diffs_bps else None,
    }


def _concurrency_and_exposure_forensics(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Sweep-line computation of peak simultaneous positions, opposing-leg hedging, and peak gross exposure."""
    events: list[tuple[int, int, float, int, str]] = []
    for p in positions:
        end_ts = p.close_ts_ms if p.close_ts_ms is not None else p.open_ts_ms + 60_000
        events.append((p.open_ts_ms, 1, p.peak_notional_usd, p.signed_dir, p.canonical_symbol))
        events.append((end_ts, -1, -p.peak_notional_usd, -p.signed_dir, p.canonical_symbol))
    events.sort(key=lambda x: (x[0], -x[1]))

    cur_pos = 0
    peak_pos = 0
    cur_gross = 0.0
    peak_gross = 0.0
    peak_gross_ts = 0
    cur_longs = 0
    cur_shorts = 0
    hedged_overlap_events = 0
    total_open_events = 0

    for ts, dp, dntl, ddir, _sym in events:
        cur_pos += dp
        cur_gross = max(0.0, cur_gross + dntl)
        if dp > 0:
            total_open_events += 1
            if ddir > 0:
                cur_longs += 1
            else:
                cur_shorts += 1
            if cur_longs > 0 and cur_shorts > 0:
                hedged_overlap_events += 1
        else:
            if ddir < 0:
                cur_longs = max(0, cur_longs - 1)
            else:
                cur_shorts = max(0, cur_shorts - 1)
        if cur_pos > peak_pos:
            peak_pos = cur_pos
        if cur_gross > peak_gross:
            peak_gross = cur_gross
            peak_gross_ts = ts

    peak_lev = None
    for p in positions:
        if p.open_ts_ms <= peak_gross_ts <= (p.close_ts_ms or peak_gross_ts) and p.equity_at_open:
            peak_lev = peak_gross / p.equity_at_open
            break

    # Prediction-market / cash-spot assets are fully collateralized (1.0x structural cap)
    all_pred = bool(positions) and all(p.asset_class == "prediction" for p in positions)
    if all_pred and peak_lev is not None:
        peak_lev = min(1.0, peak_lev)

    return {
        "peak_concurrent_positions": peak_pos,
        "peak_gross_exposure_usd": round(peak_gross, 2),
        "peak_gross_exposure_ts_ms": peak_gross_ts,
        "peak_gross_leverage_est": round(peak_lev, 3) if peak_lev is not None else None,
        "simultaneous_long_short_rate": round(hedged_overlap_events / max(1, total_open_events), 4),
    }


def enrich_positions_mae_mfe(bundle: LedgerBundle) -> dict[str, Any]:
    """Compute strict overlapping-bar intratrade MAE/MFE/capture efficiency (no ±60s contamination!)."""
    enriched = 0
    underwater_winners: list[dict[str, Any]] = []
    worst_losses: list[dict[str, Any]] = []

    for p in bundle.positions:
        df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
        if df is None or df.empty or p.avg_entry_price <= 0:
            continue
        bar_ms = int(round(infer_bar_interval_sec(df) * 1000.0))
        end_ts = p.close_ts_ms if p.close_ts_ms is not None else int(df["ts_ms"].iloc[-1])
        # Strict overlapping bars: bar [ts, ts + bar_ms) overlaps [open_ts_ms, end_ts]
        sub = df[(df["ts_ms"] > p.open_ts_ms - bar_ms) & (df["ts_ms"] <= end_ts)]
        if sub.empty:
            ts_arr = df["ts_ms"].to_numpy()
            idx = int(np.searchsorted(ts_arr, p.open_ts_ms, side="right")) - 1
            if 0 <= idx < len(df) and abs(p.open_ts_ms - int(ts_arr[idx])) <= bar_ms:
                sub = df.iloc[idx : idx + 1]
            else:
                continue

        hi = float(sub["high"].max())
        lo = float(sub["low"].min())
        ep = p.avg_entry_price
        if p.direction == "LONG":
            mae = max(0.0, (ep - lo) / ep)
            mfe = max(0.0, (hi - ep) / ep)
        else:
            mae = max(0.0, (hi - ep) / ep)
            mfe = max(0.0, (ep - lo) / ep)

        p.mae_pct = round(mae * 100.0, 4)
        p.mfe_pct = round(mfe * 100.0, 4)
        if "mark_high" in sub.columns and "mark_low" in sub.columns and sub["mark_high"].notna().any():
            mhi = float(sub["mark_high"].max())
            mlo = float(sub["mark_low"].min())
            mae_mark = max(0.0, (ep - mlo) / ep) if p.direction == "LONG" else max(0.0, (mhi - ep) / ep)
            p.mae_mark_pct = round(mae_mark * 100.0, 4)
        elif "mark_close" in sub.columns and sub["mark_close"].notna().any():
            mhi = float(sub["mark_close"].max())
            mlo = float(sub["mark_close"].min())
            mae_mark = max(0.0, (ep - mlo) / ep) if p.direction == "LONG" else max(0.0, (mhi - ep) / ep)
            p.mae_mark_pct = round(mae_mark * 100.0, 4)
        if mfe > 1e-6:
            p.capture_efficiency = round(p.return_pct_unlev / mfe, 4)
        if p.equity_at_open and p.equity_at_open > 0:
            p.floating_loss_equity_pct = round(-(mae * p.peak_notional_usd / p.equity_at_open) * 100.0, 3)

        enriched += 1
        # Exclude OPEN / TRANSFERRED_OUT positions from realized underwater-winners & worst-losses tables!
        is_closed = p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED") or (
            p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED") and p.close_ts_ms is not None
        )
        if not is_closed:
            continue
        if p.net_pnl_quote > 0 and p.mae_pct >= 20.0:
            if "underwater_winner" not in p.flags:
                p.flags.append("underwater_winner")
            underwater_winners.append(
                {
                    "symbol": p.canonical_symbol,
                    "open_ts_ms": p.open_ts_ms,
                    "direction": p.direction,
                    "mae_pct": p.mae_pct,
                    "floating_loss_equity_pct": p.floating_loss_equity_pct,
                    "net_pnl_usd": round(p.net_pnl_quote, 2),
                }
            )
        if p.net_pnl_quote < 0:
            worst_losses.append(
                {
                    "symbol": p.canonical_symbol,
                    "open_ts_ms": p.open_ts_ms,
                    "direction": p.direction,
                    "mae_pct": p.mae_pct,
                    "floating_loss_equity_pct": p.floating_loss_equity_pct,
                    "net_pnl_usd": round(p.net_pnl_quote, 2),
                }
            )

    underwater_winners.sort(key=lambda x: x["mae_pct"], reverse=True)
    worst_losses.sort(key=lambda x: x["net_pnl_usd"])
    closed_maes = [
        p.mae_pct
        for p in bundle.positions
        if p.mae_pct is not None and p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED")
    ]
    closed_mfes = [
        p.mfe_pct
        for p in bundle.positions
        if p.mfe_pct is not None and p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED")
    ]
    return {
        "enriched_positions": enriched,
        "median_mae_pct": round(float(np.median(closed_maes)), 3) if closed_maes else None,
        "median_mfe_pct": round(float(np.median(closed_mfes)), 3) if closed_mfes else None,
        "max_mae_pct": round(float(max(closed_maes)), 3) if closed_maes else None,
        "underwater_winners_20pct_count": len(underwater_winners),
        "top_underwater_winners": underwater_winners[:8],
        "worst_losses": worst_losses[:8],
    }


def extract_windowed_daily_twr(
    bundle: LedgerBundle,
) -> tuple[pd.Series, pd.Series, int, int, float]:
    """Extract calendar-day zero-filled TWR NAV & returns clamped strictly to the active trading window.

    Eliminates pre-window / post-window historical transfer zero-padding while preserving dormant
    calendar days *inside* the active trading span (`positions` & `fills` window).

    Returns `(daily_nav, daily_rets, active_trading_days, calendar_days, max_dd_pct)`.
    """
    empty = pd.Series(dtype=float)
    if len(bundle.equity_curve) < 2:
        return empty, empty, 0, 0, 0.0

    uses_twr = any(pt.twr_index is not None for pt in bundle.equity_curve)
    eq_df = pd.DataFrame(
        [
            {
                "ts_ms": int(pt.timestamp_ms),
                "val": float(pt.twr_index if pt.twr_index is not None else pt.equity_usd),
            }
            for pt in bundle.equity_curve
            if (pt.twr_index is not None or pt.equity_usd is not None)
        ]
    )
    if len(eq_df) < 2:
        return empty, empty, 0, 0, 0.0
    eq_df = eq_df.sort_values("ts_ms").reset_index(drop=True)
    eq_df["day"] = pd.to_datetime(eq_df["ts_ms"], unit="ms", utc=True).dt.floor("D")

    # Determine active trading window strictly from positive position/fill timestamps
    trade_ts: list[int] = []
    for p in bundle.positions:
        if p.open_ts_ms and p.open_ts_ms > 0:
            trade_ts.append(int(p.open_ts_ms))
        if p.close_ts_ms and p.close_ts_ms > 0:
            trade_ts.append(int(p.close_ts_ms))
    for f in bundle.fills:
        if f.timestamp_ms and f.timestamp_ms > 0:
            trade_ts.append(int(f.timestamp_ms))

    if trade_ts:
        win_start_day = pd.to_datetime(min(trade_ts), unit="ms", utc=True).floor("D")
        win_end_day = pd.to_datetime(max(trade_ts), unit="ms", utc=True).floor("D")
    else:
        win_start_day = eq_df["day"].min()
        win_end_day = eq_df["day"].max()

    prior_pts = eq_df[eq_df["day"] < win_start_day]
    if not prior_pts.empty:
        anchor_val = float(prior_pts["val"].iloc[-1])
    else:
        anchor_val = 1.0 if uses_twr else float(eq_df["val"].iloc[0])

    win_eq = eq_df[(eq_df["day"] >= win_start_day) & (eq_df["day"] <= win_end_day)]
    if win_eq.empty:
        win_eq = eq_df
        win_start_day = eq_df["day"].min()
        win_end_day = eq_df["day"].max()
        anchor_val = 1.0 if uses_twr else float(eq_df["val"].iloc[0])

    daily_in_win = win_eq.groupby("day")["val"].last().sort_index()
    active_trading_days = int(len(daily_in_win))

    anchor_day = win_start_day - pd.Timedelta(days=1)
    anchored_raw = pd.concat(
        [pd.Series([anchor_val], index=pd.DatetimeIndex([anchor_day])), daily_in_win]
    )
    full_idx = pd.date_range(anchor_day, win_end_day, freq="D", tz="UTC")
    daily_nav = anchored_raw.reindex(full_idx).ffill()
    daily_rets = daily_nav.pct_change().dropna()
    calendar_days = int(len(daily_rets))

    vals = pd.Series([anchor_val, *win_eq["val"].to_list()], dtype=float)
    roll_max = vals.cummax()
    dd = (vals - roll_max) / roll_max.replace(0, np.nan)
    max_dd_pct = float(dd.min() * 100.0) if not dd.dropna().empty else 0.0
    return daily_nav, daily_rets, active_trading_days, calendar_days, max_dd_pct


def run_execution_forensics(bundle: LedgerBundle) -> dict[str, Any]:
    """Execute complete deterministic execution forensics on a LedgerBundle."""
    positions = bundle.positions
    closed = [
        p
        for p in positions
        if p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED")
        or (p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED") and p.close_ts_ms is not None)
    ]
    partial_positions = [p for p in positions if p.status == "PARTIALLY_CLOSED"]
    partial_pnl = sum(p.net_pnl_quote for p in partial_positions)

    pnls = [p.net_pnl_quote for p in closed]
    wins = [x for x in pnls if x > 0]
    losses = [x for x in pnls if x < 0]
    net_pnl = sum(pnls)
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    win_rate = len(wins) / max(1, len(closed))
    pf = (gross_profit / gross_loss) if gross_loss > 1e-9 else (float("inf") if gross_profit > 0 else 0.0)
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean([abs(x) for x in losses])) if losses else 0.0
    payoff_ratio = (avg_win / avg_loss) if avg_loss > 1e-9 else None

    holds = [p.hold_duration_sec for p in closed if p.hold_duration_sec is not None and p.hold_duration_sec >= 0]
    win_holds = [p.hold_duration_sec for p in closed if p.net_pnl_quote > 0 and p.hold_duration_sec is not None]
    loss_holds = [p.hold_duration_sec for p in closed if p.net_pnl_quote < 0 and p.hold_duration_sec is not None]

    # Calendar-day zero-filled TWR Sharpe & MaxDD strictly clamped to active trading window!
    daily_sharpe = 0.0
    _daily_nav, daily_rets, active_trading_days, calendar_days, max_dd_pct = extract_windowed_daily_twr(bundle)
    if len(daily_rets) >= 2 and daily_rets.std(ddof=1) > 1e-12:
        daily_sharpe = float(daily_rets.mean() / daily_rets.std(ddof=1) * math.sqrt(365.0))

    # PnL concentration & Leave-Top-K-Out
    sorted_wins = sorted(wins, reverse=True)
    top1_share = (sorted_wins[0] / net_pnl) if net_pnl > 1e-9 and sorted_wins else None
    top2_share = (sum(sorted_wins[:2]) / net_pnl) if net_pnl > 1e-9 and len(sorted_wins) >= 2 else None
    top5_share = (sum(sorted_wins[:5]) / net_pnl) if net_pnl > 1e-9 and len(sorted_wins) >= 5 else None
    pnl_ex_top2 = net_pnl - sum(sorted_wins[:2])

    # Entry mode counts (both PASSIVE_LIMIT and PASSIVE_LIMIT_SCALED are passive!)
    mode_counts = Counter(p.entry_mode for p in positions)
    covered_n = sum(v for k, v in mode_counts.items() if k != "UNCOVERED")
    passive_n = mode_counts.get("PASSIVE_LIMIT", 0) + mode_counts.get("PASSIVE_LIMIT_SCALED", 0)
    passive_share = passive_n / max(1, covered_n)

    # Logical-order fragmentation & placement lag stats
    all_logical = aggregate_fills_to_logical_orders(bundle.fills) if bundle.fills else []
    fills_per_order = [o.n_raw_fills for o in all_logical]
    w0, w1 = bundle.window_ms
    span_days = max(1.0, (w1 - w0) / 86_400_000.0) if (w1 > w0) else 1.0
    logical_orders_per_day = len(all_logical) / span_days if all_logical else 0.0

    lags = [f.placement_lag_sec for f in bundle.fills if f.placement_lag_sec is not None and f.placement_lag_sec >= 0]
    limit_lags = [
        f.placement_lag_sec
        for f in bundle.fills
        if f.order_type == "LIMIT" and f.placement_lag_sec is not None and f.placement_lag_sec > 0
    ]

    # Maker ratio, Funding carry & Protocol rebates/yield breakdown
    maker_ratios = [p.maker_ratio for p in positions if p.maker_ratio is not None]
    total_funding = sum(p.total_funding_quote for p in positions)
    if total_funding == 0.0 and bundle.cashflows:
        total_funding = sum(c.amount_quote for c in bundle.cashflows if c.event_type in ("FUNDING", "SWAP"))

    rebates_by_type: dict[str, float] = defaultdict(float)
    for cf in bundle.cashflows:
        if cf.event_type in PROTOCOL_INCOME_TYPES:
            rebates_by_type[cf.event_type] += cf.amount_quote
    rebates_and_yield_usd = sum(rebates_by_type.values())
    all_in_net_pnl = net_pnl + rebates_and_yield_usd + partial_pnl

    gross_price_pnl = sum(p.gross_pnl_quote for p in closed)
    carry_denom = net_pnl + rebates_by_type.get("YIELD", 0.0)
    carry_share = ((total_funding + rebates_by_type.get("YIELD", 0.0)) / carry_denom) if abs(carry_denom) > 1e-6 else 0.0
    carry_dominance = abs(total_funding + rebates_by_type.get("YIELD", 0.0)) / max(
        abs(gross_price_pnl) + abs(total_funding) + abs(rebates_by_type.get("YIELD", 0.0)), 1e-6
    )

    # Pyramiding vs. Averaging-Down index (positive on winners = CTA pyramiding; negative on losers = martingale)
    pyr_vals: list[float] = []
    for p in closed:
        if p.initial_entry_price and p.initial_entry_price > 0 and p.entry_order_count >= 2:
            pyr = p.signed_dir * (p.avg_entry_price / p.initial_entry_price - 1.0) * 100.0
            pyr_vals.append(pyr)

    # Enrich MAE/MFE against OHLCV if present
    mae_mfe = enrich_positions_mae_mfe(bundle)

    # Portfolio waves, structural regime breaks & add-direction audit (`RFC-V052-FORENSICS-ADD-DIRECTION`)
    portfolio_waves = _portfolio_wave_forensics(positions)
    regime_shift = _structural_regime_shift_forensics(positions)
    add_direction_audit = _add_direction_forensics(positions)

    # Direction & symbol breakdown
    long_pos = [p for p in closed if p.direction == "LONG"]
    short_pos = [p for p in closed if p.direction == "SHORT"]
    sym_counter = Counter(p.canonical_symbol for p in closed)

    return {
        "headline": {
            "total_positions": len(positions),
            "closed_positions": len(closed),
            "partially_closed_positions": len(partial_positions),
            "partially_closed_pnl_usd": round(partial_pnl, 2),
            "total_fills": len(bundle.fills),
            "logical_orders_count": len(all_logical),
            "unique_symbols": len(sym_counter),
            "top_symbols": sym_counter.most_common(10),
            "long_count": len(long_pos),
            "short_count": len(short_pos),
            "net_pnl_usd": round(net_pnl, 2),
            "rebates_and_yield_usd": round(rebates_and_yield_usd, 2),
            "rebates_by_type": {k: round(v, 2) for k, v in sorted(rebates_by_type.items())},
            "all_in_net_pnl_usd": round(all_in_net_pnl, 2),
            "total_fees_usd": round(sum(p.total_fees_quote for p in closed), 2),
            "total_funding_usd": round(total_funding, 2),
            "carry_pnl_share": round(carry_share, 4),
            "carry_dominance_ratio": round(carry_dominance, 4),
            "win_rate": round(win_rate, 4),
            "profit_factor": round(pf, 3) if math.isfinite(pf) else 999.0,
            "payoff_ratio": round(payoff_ratio, 3) if payoff_ratio is not None else None,
            "daily_sharpe_ann": round(daily_sharpe, 3),
            "active_trading_days": active_trading_days,
            "calendar_days": calendar_days,
            "max_drawdown_pct": round(max_dd_pct, 3),
            "median_hold_sec": round(float(np.median(holds)), 2) if holds else None,
            "p90_hold_sec": round(float(np.percentile(holds, 90)), 2) if holds else None,
            "win_median_hold_sec": round(float(np.median(win_holds)), 2) if win_holds else None,
            "loss_median_hold_sec": round(float(np.median(loss_holds)), 2) if loss_holds else None,
            "top1_pnl_share": round(top1_share, 4) if top1_share is not None else None,
            "top2_pnl_share": round(top2_share, 4) if top2_share is not None else None,
            "top5_pnl_share": round(top5_share, 4) if top5_share is not None else None,
            "pnl_ex_top2_usd": round(pnl_ex_top2, 2),
            "pyramiding_index_mean_pct": round(float(np.mean(pyr_vals)), 3) if pyr_vals else None,
        },
        "reconciliation": bundle.metadata.get("reconcile_summary", {"status": "reconstructed_from_fills"}),
        "platform_summary": bundle.metadata.get("platform_summary"),
        "implied_cost_forensics": bundle.metadata.get("implied_cost_forensics"),
        "execution_modes": {
            "counts": dict(mode_counts),
            "covered_positions": covered_n,
            "passive_limit_share": round(passive_share, 4),
            "median_maker_ratio": round(float(np.median(maker_ratios)), 4) if maker_ratios else None,
            "median_fills_per_order": round(float(np.median(fills_per_order)), 2) if fills_per_order else None,
            "logical_orders_per_day": round(logical_orders_per_day, 2),
            "median_placement_lag_sec": round(float(np.median(lags)), 3) if lags else None,
            "median_limit_resting_lag_sec": round(float(np.median(limit_lags)), 3) if limit_lags else None,
        },
        "clock_regularity": _clock_regularity_forensics(positions, bundle.fills),
        "portfolio_waves": portfolio_waves,
        "structural_regime_shift": regime_shift,
        "ladder_and_ticks": _ladder_and_tick_forensics(positions),
        "add_direction_audit": add_direction_audit,
        "sizing_law": _sizing_law_forensics(positions, bundle, portfolio_waves, add_direction_audit=add_direction_audit),
        "exit_slicing": _twap_slicing_forensics(positions),
        "sibling_sync": _sibling_account_forensics(positions, bundle.sibling_positions, bundle.sibling_name),
        "concurrency_and_exposure": _concurrency_and_exposure_forensics(positions),
        "mae_mfe": mae_mfe,
    }
