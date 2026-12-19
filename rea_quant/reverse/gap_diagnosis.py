"""Unified 4-Layer Dev-Only Gap Diagnosis Engine (`rea-quant diagnose-gap`: XM-V03-01 + XS-V03-02 + QS-V03-03)."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rea_quant.forensics.execution import _clock_regularity_forensics, extract_windowed_daily_twr
from rea_quant.ingest import load_ledger
from rea_quant.ingest.market_data import (
    build_causal_universe_panel,
    infer_bar_interval_sec,
    load_local_market_context,
    lookup_market_df,
    parse_timestamp_ms,
)
from rea_quant.reverse.kernels import CAUSAL_CASH_REGIME_RULES, utc_day_str
from rea_quant.reverse.kernels.cross_sectional import compute_causal_xs_factor_panel
from rea_quant.reverse.observability import (
    _cliffs_delta,
    build_causal_features,
    select_dev_benchmarks,
)
from rea_quant.reverse.stats_lockbox import TrialLedger
from rea_quant.schema import CanonicalPosition, LedgerBundle


class VirginLockboxBarrierError(PermissionError):
    """Raised when `diagnose-gap` attempts to inspect any timestamp >= registered `virgin_start_ts_ms`."""


def _find_registered_virgin_start_ms(
    ledger_or_pkg_dir: Path,
    sim_path: Path | None,
    virgin_manifest: Path | None,
) -> tuple[int | None, str | None]:
    """Scan package dir, sim dir, and explicit manifest for a registered `virgin_start_ts_ms`."""
    candidates: list[Path] = []
    if virgin_manifest is not None:
        candidates.append(virgin_manifest)
    if ledger_or_pkg_dir.is_dir():
        candidates.append(ledger_or_pkg_dir / "lockbox_freeze.json")
    else:
        candidates.append(ledger_or_pkg_dir.parent / "lockbox_freeze.json")
    if sim_path is not None:
        sdir = sim_path if sim_path.is_dir() else sim_path.parent
        candidates.append(sdir / "lockbox_freeze.json")
        candidates.append(sdir.parent / "lockbox_freeze.json")

    seen: set[Path] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen or not rp.exists():
            continue
        seen.add(rp)
        try:
            doc = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        for key in ("virgin_start_ts_ms", "virgin_start_utc", "holdout_start_ts_ms"):
            if doc.get(key) is not None:
                val = parse_timestamp_ms(doc[key])
                if val is not None and val > 0:
                    return int(val), str(rp)
    return None, None


def _bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    qs = np.ones(m, dtype=float)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        rank = rank_rev + 1
        q = min(running_min, float(pvals[idx]) * m / float(rank))
        running_min = q
        qs[idx] = min(1.0, max(0.0, q))
    return qs.tolist()


def _compare_feature_groups(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    feature_names: list[str],
    n_subperiods: int = 3,
) -> list[dict[str, Any]]:
    """Run Mann-Whitney U + Cliff's delta + BH-FDR + chronological sub-period sign consistency."""
    if len(rows_a) < 5 or len(rows_b) < 5:
        return []

    all_ts = np.array([int(r["ts_ms"]) for r in rows_a] + [int(r["ts_ms"]) for r in rows_b], dtype=np.int64)
    ts_bounds = np.quantile(all_ts, np.linspace(0.0, 1.0, max(2, n_subperiods) + 1))

    raw_rows: list[dict[str, Any]] = []
    for fname in feature_names:
        va = np.array([float(r["features"].get(fname, np.nan)) for r in rows_a], dtype=float)
        ta = np.array([int(r["ts_ms"]) for r in rows_a], dtype=np.int64)
        vb = np.array([float(r["features"].get(fname, np.nan)) for r in rows_b], dtype=float)
        tb = np.array([int(r["ts_ms"]) for r in rows_b], dtype=np.int64)

        fa = np.isfinite(va)
        fb = np.isfinite(vb)
        if fa.sum() < 5 or fb.sum() < 5:
            continue
        xa, xb = va[fa], vb[fb]
        if float(np.std(np.concatenate([xa, xb]))) < 1e-12:
            continue

        _, pv = stats.mannwhitneyu(xa, xb, alternative="two-sided")
        delta = _cliffs_delta(xa, xb)
        sign_main = 1 if delta >= 0 else -1

        sub_tested = 0
        sub_consistent = 0
        for s_i in range(max(1, n_subperiods)):
            t0, t1 = float(ts_bounds[s_i]), float(ts_bounds[s_i + 1])
            if s_i == n_subperiods - 1:
                ma = fa & (ta >= t0) & (ta <= t1)
                mb = fb & (tb >= t0) & (tb <= t1)
            else:
                ma = fa & (ta >= t0) & (ta < t1)
                mb = fb & (tb >= t0) & (tb < t1)
            if ma.sum() >= 2 and mb.sum() >= 2:
                sub_tested += 1
                sd = _cliffs_delta(va[ma], vb[mb])
                if (sd > 0 and sign_main > 0) or (sd < 0 and sign_main < 0):
                    sub_consistent += 1

        raw_rows.append(
            {
                "feature": fname,
                "n_a": int(fa.sum()),
                "n_b": int(fb.sum()),
                "median_a": round(float(np.median(xa)), 6),
                "median_b": round(float(np.median(xb)), 6),
                "cliffs_delta": round(delta, 4),
                "p_value": float(pv),
                "subperiod_consistent": int(sub_consistent),
                "subperiod_tested": int(sub_tested),
                "preferred_op": ">=" if delta >= 0 else "<=",
            }
        )

    if not raw_rows:
        return []

    qs = _bh_fdr([r["p_value"] for r in raw_rows])
    for r, qv in zip(raw_rows, qs):
        r["fdr_q"] = round(float(qv), 6)
        r["p_value"] = round(float(r["p_value"]), 8)

    raw_rows.sort(
        key=lambda r: (
            0 if r["fdr_q"] < 0.05 else (1 if r["fdr_q"] < 0.10 else 2),
            -(r["subperiod_consistent"] / max(1, r["subperiod_tested"])),
            -abs(r["cliffs_delta"]),
            r["p_value"],
        )
    )
    return raw_rows


def _match_events_at_tolerance(
    sim_in_win: list[dict[str, Any]],
    real_in_win: list[CanonicalPosition],
    tol_ms: int,
) -> dict[str, Any]:
    """Greedy 1-to-1 event matching on `(symbol, direction, |dt| <= tol_ms)` + 4 FP subtypes."""
    pairs: list[tuple[int, int, int]] = []
    for si, st in enumerate(sim_in_win):
        s_sym = str(st["symbol"]).upper()
        s_dir = str(st["direction"]).upper()
        s_ts = int(st["open_ts_ms"])
        for ri, rp in enumerate(real_in_win):
            if rp.canonical_symbol.upper() == s_sym and rp.direction.upper() == s_dir:
                dt = abs(s_ts - int(rp.open_ts_ms))
                if dt <= tol_ms:
                    pairs.append((dt, si, ri))
    pairs.sort(key=lambda x: x[0])

    matched_sim: set[int] = set()
    matched_real: set[int] = set()
    for _, si, ri in pairs:
        if si not in matched_sim and ri not in matched_real:
            matched_sim.add(si)
            matched_real.add(ri)

    # Index real positions for mutually exclusive FP subtype classification
    real_by_sym: dict[str, list[CanonicalPosition]] = defaultdict(list)
    real_sym_days: set[tuple[str, str]] = set()
    for rp in real_in_win:
        rs = rp.canonical_symbol.upper()
        real_by_sym[rs].append(rp)
        real_sym_days.add((rs, utc_day_str(int(rp.open_ts_ms))))

    fp_subtypes = {"opp_dir_near": 0, "timing_drift": 0, "same_sym_day": 0, "phantom": 0}
    phantom_sim_idx: set[int] = set()
    for si, st in enumerate(sim_in_win):
        if si in matched_sim:
            continue
        s_sym = str(st["symbol"]).upper()
        s_dir = str(st["direction"]).upper()
        s_ts = int(st["open_ts_ms"])
        cands = real_by_sym.get(s_sym, [])
        if any(rp.direction.upper() != s_dir and abs(s_ts - int(rp.open_ts_ms)) <= tol_ms for rp in cands):
            fp_subtypes["opp_dir_near"] += 1
        elif any(rp.direction.upper() == s_dir and abs(s_ts - int(rp.open_ts_ms)) <= 4 * tol_ms for rp in cands):
            fp_subtypes["timing_drift"] += 1
        elif (s_sym, utc_day_str(s_ts)) in real_sym_days:
            fp_subtypes["same_sym_day"] += 1
        else:
            fp_subtypes["phantom"] += 1
            phantom_sim_idx.add(si)

    tp_sim = len(matched_sim)
    fp_sim = len(sim_in_win) - tp_sim
    tp_real = len(matched_real)
    fn_real = len(real_in_win) - tp_real
    prec = tp_sim / max(1, tp_sim + fp_sim)
    rec = tp_real / max(1, tp_real + fn_real)
    f1 = (2.0 * prec * rec / max(prec + rec, 1e-12)) if (prec + rec) > 0 else 0.0

    return {
        "tp_sim": tp_sim,
        "fp_sim": fp_sim,
        "tp_real": tp_real,
        "fn_real": fn_real,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "fp_subtypes": fp_subtypes,
        "_matched_sim_idx": matched_sim,
        "_matched_real_idx": matched_real,
        "_phantom_sim_idx": phantom_sim_idx,
    }


def _build_orthogonality_loso_shortlist(
    tp_rows: list[dict[str, Any]],
    fp_rows: list[dict[str, Any]],
    sep_rows: list[dict[str, Any]],
    fdr_alpha: float = 0.05,
    n_subperiods: int = 3,
    max_clauses: int = 3,
    direction: str = "BOTH",
    n_real_dev_positions: int = 0,
    rejected_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Dev-only orthogonality-clustered LOSO declarative filter shortlist (`<= max_clauses`) with Recall/Trade-Ratio Guard."""
    min_cons = max(1, n_subperiods - 1) if n_subperiods >= 2 else 1
    eligible = [
        r
        for r in sep_rows
        if r["fdr_q"] < fdr_alpha
        and abs(r["cliffs_delta"]) >= 0.15
        and r["subperiod_consistent"] >= min(min_cons, max(1, r["subperiod_tested"]))
    ]
    if not eligible or not tp_rows or not fp_rows:
        return []

    all_rows = tp_rows + fp_rows
    y_all = np.array([1] * len(tp_rows) + [0] * len(fp_rows), dtype=int)
    tp_mask = y_all == 1
    n_tp_total = int(tp_mask.sum())
    min_remaining_sim = max(10, int(math.ceil(0.25 * n_real_dev_positions))) if n_real_dev_positions > 0 else 0
    enforce_sim_floor = bool(min_remaining_sim > 0 and len(all_rows) >= min_remaining_sim)

    ts_all = np.array([int(r["ts_ms"]) for r in all_rows], dtype=np.int64)
    ts_bounds = np.quantile(ts_all, np.linspace(0.0, 1.0, max(2, n_subperiods) + 1))

    # Orthogonality clustering: skip features with |Spearman rho| >= 0.70 against already selected representatives
    selected_feats: list[dict[str, Any]] = []
    selected_vecs: list[np.ndarray] = []
    for row in eligible:
        fname = row["feature"]
        vec = np.array([float(r["features"].get(fname, np.nan)) for r in all_rows], dtype=float)
        if np.isfinite(vec).sum() < 10:
            continue
        is_redundant = False
        for prev_v in selected_vecs:
            both = np.isfinite(vec) & np.isfinite(prev_v)
            if both.sum() >= 10 and np.std(vec[both]) > 1e-12 and np.std(prev_v[both]) > 1e-12:
                rho = float(stats.spearmanr(vec[both], prev_v[both])[0])
                if np.isfinite(rho) and abs(rho) >= 0.70:
                    is_redundant = True
                    break
        if not is_redundant:
            selected_feats.append(row)
            selected_vecs.append(vec)
        if len(selected_feats) >= max_clauses * 2:
            break

    shortlist: list[dict[str, Any]] = []
    cum_sim_mask = np.ones(len(all_rows), dtype=bool)

    for row, vec in zip(selected_feats, selected_vecs):
        if len(shortlist) >= max_clauses:
            break
        fname = row["feature"]
        op = row["preferred_op"]
        finite = np.isfinite(vec)
        tp_vals = vec[tp_mask & finite]
        if len(tp_vals) < 5:
            continue

        # Candidate thresholds from pooled quantiles (evaluated strictly via LOSO + Recall/Trade-Ratio Guard!)
        cand_thrs = np.unique(np.percentile(vec[finite], [10, 20, 30, 40, 50, 60, 70, 80, 90]))
        best_thr: float | None = None
        best_loso_gain = -1e9
        best_loso_recall = 0.0
        best_stack_mask: np.ndarray | None = None
        best_stack_tp_rec = 0.0
        best_stack_sim_n = 0
        base_prec = float(y_all[finite].mean())
        prev_stack_prec = int((cum_sim_mask & tp_mask).sum()) / max(1, int(cum_sim_mask.sum()))

        for thr in cand_thrs:
            c_mask = finite & ((vec >= thr) if op == ">=" else (vec <= thr))
            stack_mask = cum_sim_mask & c_mask
            stack_tp_rec = int((stack_mask & tp_mask).sum()) / max(1, n_tp_total)
            stack_sim_n = int(stack_mask.sum())
            stack_prec = int((stack_mask & tp_mask).sum()) / max(1, stack_sim_n)

            # Hard Recall & Trade-Ratio Preservation Guard (`v0.3.1`):
            # NEVER prune > 80% of Dev TPs or drop remaining sim trades < max(10, 0.25 * n_real_dev_positions)!
            if stack_tp_rec < 0.20:
                continue
            if enforce_sim_floor and stack_sim_n < min_remaining_sim:
                continue
            if len(shortlist) >= 1 and stack_prec <= prev_stack_prec + 1e-4:
                continue

            fold_gains: list[float] = []
            fold_recalls: list[float] = []
            for s_i in range(max(1, n_subperiods)):
                t0, t1 = float(ts_bounds[s_i]), float(ts_bounds[s_i + 1])
                te_m = finite & ((ts_all >= t0) & (ts_all <= t1) if s_i == n_subperiods - 1 else (ts_all >= t0) & (ts_all < t1))
                if y_all[te_m].sum() < 2:
                    continue
                pred = (vec[te_m] >= thr) if op == ">=" else (vec[te_m] <= thr)
                if pred.sum() < 2:
                    continue
                tp_f = int((pred & (y_all[te_m] == 1)).sum())
                rec_f = tp_f / max(1, int(y_all[te_m].sum()))
                prec_f = tp_f / max(1, int(pred.sum()))
                if rec_f >= 0.40:
                    fold_gains.append(prec_f - base_prec)
                    fold_recalls.append(rec_f)
            if fold_gains:
                mg = float(np.mean(fold_gains))
                if mg > 0.0 and mg > best_loso_gain:
                    best_loso_gain = mg
                    best_thr = float(thr)
                    best_loso_recall = float(np.mean(fold_recalls))
                    best_stack_mask = stack_mask
                    best_stack_tp_rec = stack_tp_rec
                    best_stack_sim_n = stack_sim_n

        # Fallback check on median TP threshold ONLY if it strictly satisfies the Recall/Trade-Ratio & precision-lift guards
        if best_thr is None:
            med_thr = float(np.median(tp_vals))
            c_mask = finite & ((vec >= med_thr) if op == ">=" else (vec <= med_thr))
            stack_mask = cum_sim_mask & c_mask
            stack_tp_rec = int((stack_mask & tp_mask).sum()) / max(1, n_tp_total)
            stack_sim_n = int(stack_mask.sum())
            stack_prec = int((stack_mask & tp_mask).sum()) / max(1, stack_sim_n)
            passes_prec = (len(shortlist) == 0) or (stack_prec > prev_stack_prec + 1e-4)
            if stack_tp_rec >= 0.20 and (not enforce_sim_floor or stack_sim_n >= min_remaining_sim) and passes_prec:
                best_thr = med_thr
                best_loso_gain = 0.0
                best_loso_recall = stack_tp_rec
                best_stack_mask = stack_mask
                best_stack_tp_rec = stack_tp_rec
                best_stack_sim_n = stack_sim_n
            else:
                if rejected_out is not None:
                    rejected_out.append(
                        {
                            "feature": fname,
                            "op": op,
                            "direction": direction,
                            "reason": "RECALL_OR_TRADE_RATIO_GUARD_REJECTED",
                            "median_thr_stack_tp_recall": round(stack_tp_rec, 4),
                            "median_thr_stack_sim_retained": stack_sim_n,
                            "min_remaining_sim_floor": min_remaining_sim,
                        }
                    )
                continue

        assert best_stack_mask is not None
        cum_sim_mask = best_stack_mask
        shortlist.append(
            {
                "feature": fname,
                "op": op,
                "threshold": round(best_thr, 6),
                "direction": direction,
                "fdr_q": row["fdr_q"],
                "cliffs_delta": row["cliffs_delta"],
                "subperiod_consistent": row["subperiod_consistent"],
                "subperiod_tested": row["subperiod_tested"],
                "loso_precision_gain": round(best_loso_gain, 4) if best_loso_gain > -1e8 else 0.0,
                "loso_recall": round(best_loso_recall, 4),
                "stack_tp_recall": round(best_stack_tp_rec, 4),
                "stack_sim_retained": int(best_stack_sim_n),
            }
        )
    return shortlist[:max_clauses]


# ---------------------------------------------------------------------------
# Layer B: Cross-Sectional Factor Top-K Overlap & FP-vs-TP Auditor (`XS-V03-02`)
# ---------------------------------------------------------------------------


def audit_xs_selection(
    positions: list[CanonicalPosition],
    market_ohlcv: dict[str, pd.DataFrame],
    funding_map: dict[str, pd.DataFrame] | None = None,
    manifest: dict[str, Any] | None = None,
    dev_start_ms: int | None = None,
    dev_end_ms: int | None = None,
    universe_top_n: int = 80,
    rebalance_hour_utc: int | None = None,
    factors: tuple[str, ...] = (
        "ret_1d",
        "ret_3d",
        "skip14_2",
        "vol_adj_skip14_2",
        "ret_14d",
        "vol_adj_ret_14d",
        "ret_7d",
        "ret_30d",
        "vol_adj_ret_30d",
        "lowvol_mom_30d",
        "liq_mom_carry_30d",
    ),
) -> dict[str, Any]:
    """Audit Cross-Sectional Top-K symbol overlap & FP-vs-TP lagged volatility/liquidity bias (strictly causal!)."""
    if len(market_ohlcv) < 5 or not positions:
        return {"applicable": False, "reason": "insufficient_universe_or_positions", "n_factors_tested": 0}

    # Strictly truncate market_ohlcv < dev_end_ms so zero future bars leak
    trunc_ohlcv: dict[str, pd.DataFrame] = {}
    for s, df in market_ohlcv.items():
        if df is None or df.empty:
            continue
        sub = df[df["ts_ms"] < dev_end_ms].reset_index(drop=True) if dev_end_ms is not None else df
        if not sub.empty:
            sub.attrs.update(df.attrs)
            trunc_ohlcv[s] = sub

    panel = build_causal_universe_panel(
        trunc_ohlcv,
        funding_map=funding_map,
        manifest=manifest,
        top_n=universe_top_n,
        vol_lookback_days=14.0,
        min_history_days=7.0,
        shift_bars=1,
    )
    if panel.close.empty:
        return {"applicable": False, "reason": "empty_causal_panel", "n_factors_tested": 0}

    # Infer rebalance_hour_utc from Rayleigh phase if not explicitly passed (NEVER hardcoded midday!)
    if rebalance_hour_utc is None:
        clk = _clock_regularity_forensics(positions, [])
        if clk.get("dominant_utc_phase_hour") is not None:
            rebal_hr = int(round(float(clk["dominant_utc_phase_hour"]))) % 24
        else:
            hrs = [datetime.fromtimestamp(p.open_ts_ms / 1000.0, tz=timezone.utc).hour for p in positions if p.open_ts_ms > 0]
            rebal_hr = Counter(hrs).most_common(1)[0][0] if hrs else 0
    else:
        rebal_hr = int(rebalance_hour_utc) % 24

    ts_all = panel.close.index.to_numpy(dtype=np.int64)
    syms = list(panel.close.columns)
    sym_set = set(syms)
    bars_per_day = max(1, int(round(86_400.0 / max(panel.bar_interval_sec, 1.0))))
    bar_ms = max(1_000, int(round(panel.bar_interval_sec * 1000.0)))

    # Map each UTC day in Dev window to its rebalance bar index & real active symbols at [rebal_ts, rebal_ts + 24h)
    valid_pos = [
        p
        for p in positions
        if (dev_start_ms is None or p.open_ts_ms >= dev_start_ms)
        and (dev_end_ms is None or p.open_ts_ms < dev_end_ms)
        and p.canonical_symbol in sym_set
    ]
    if not valid_pos:
        return {"applicable": False, "reason": "no_positions_in_window", "n_factors_tested": 0}

    t_min = max(int(ts_all[0]), dev_start_ms if dev_start_ms is not None else min(p.open_ts_ms for p in valid_pos))
    t_max = min(int(ts_all[-1]), (dev_end_ms - 1) if dev_end_ms is not None else max((p.close_ts_ms or p.open_ts_ms) for p in valid_pos))
    day0_ms = (t_min // 86_400_000) * 86_400_000
    day1_ms = (t_max // 86_400_000) * 86_400_000

    rebal_days: list[tuple[int, int, set[str], set[str]]] = []  # (rebal_ts_ms, bar_idx, real_longs, real_shorts)
    cur_day = day0_ms
    while cur_day <= day1_ms:
        rebal_ts = cur_day + rebal_hr * 3_600_000
        if (dev_start_ms is None or rebal_ts >= dev_start_ms) and (dev_end_ms is None or rebal_ts < dev_end_ms):
            # Sample active holdings at rebal_ts + 1h OR opened inside [rebal_ts, rebal_ts + 24h)
            probe_ts = rebal_ts + 3_600_000
            active_longs: set[str] = set()
            active_shorts: set[str] = set()
            for p in valid_pos:
                if (p.open_ts_ms <= probe_ts <= (p.close_ts_ms or (p.open_ts_ms + 86_400_000))) or (
                    rebal_ts <= p.open_ts_ms < rebal_ts + 86_400_000
                ):
                    if p.direction == "SHORT":
                        active_shorts.add(p.canonical_symbol)
                    else:
                        active_longs.add(p.canonical_symbol)
            if active_longs or active_shorts:
                # Bar index for strictly causal evaluation at rebal_ts (score matrix already shifted by 1 bar!)
                b_idx = int(np.searchsorted(ts_all, rebal_ts, side="right")) - 1
                if b_idx >= 0 and abs(rebal_ts - int(ts_all[b_idx])) <= max(bar_ms, 86_400_000):
                    rebal_days.append((rebal_ts, b_idx, active_longs, active_shorts))
        cur_day += 86_400_000

    if len(rebal_days) < 3:
        return {"applicable": False, "reason": "fewer_than_3_active_rebalance_days", "n_factors_tested": 0}

    # Precompute strictly lagged volatility and log quote-volume for FP-vs-TP diagnostic
    c_lag = panel.close.shift(1).clip(lower=1e-9)
    log_r = np.log(c_lag / c_lag.shift(1).clip(lower=1e-9))
    b14 = max(2, 14 * bars_per_day)
    rv_14d_df = log_r.rolling(b14, min_periods=max(2, min(b14, bars_per_day * 3))).std() * np.sqrt(float(b14))
    qv_14d_df = np.log1p(panel.quote_volume.shift(1).rolling(b14, min_periods=1).mean().clip(lower=0.0))
    elig_mat = panel.eligible_mask.to_numpy(dtype=bool)

    factor_results: list[dict[str, Any]] = []
    fp_tp_vol_ratios: dict[str, dict[str, Any]] = {}

    for fname in factors:
        scores_df, _ = compute_causal_xs_factor_panel(panel, factor_name=fname)
        s_mat = scores_df.to_numpy(dtype=float)
        overlaps: list[float] = []
        jaccards: list[float] = []
        fp_vols: list[float] = []
        tp_vols: list[float] = []
        fp_qvs: list[float] = []
        tp_qvs: list[float] = []

        for _rts, b_idx, real_longs, real_shorts in rebal_days:
            k_l = len(real_longs)
            k_s = len(real_shorts)
            k_tot = k_l + k_s
            valid_c = [j for j in range(len(syms)) if bool(elig_mat[b_idx, j]) and np.isfinite(s_mat[b_idx, j])]
            if len(valid_c) < max(1, min(k_tot, len(real_longs | real_shorts))):
                continue
            valid_c.sort(key=lambda j: (-float(s_mat[b_idx, j]), syms[j]))
            pred_longs = {syms[j] for j in valid_c[:k_l]} if k_l > 0 else set()
            if k_s > 0:
                short_pool = [j for j in valid_c if syms[j] not in pred_longs]
                if len(short_pool) < k_s:
                    short_pool = valid_c
                pred_shorts = {syms[j] for j in short_pool[-k_s:]}
            else:
                pred_shorts = set()

            tp_l = pred_longs & real_longs
            fp_l = pred_longs - real_longs
            tp_s_dir = pred_shorts & real_shorts
            fp_s_dir = pred_shorts - real_shorts
            tp_cnt = len(tp_l) + len(tp_s_dir)
            union_cnt = len(pred_longs | real_longs) + len(pred_shorts | real_shorts)
            overlaps.append(tp_cnt / max(1, k_tot))
            jaccards.append(tp_cnt / max(1, union_cnt))
            tp_s = tp_l | tp_s_dir
            fp_s = fp_l | fp_s_dir

            for s in tp_s:
                rv = float(rv_14d_df.iloc[b_idx][s])
                qv = float(qv_14d_df.iloc[b_idx][s])
                if np.isfinite(rv):
                    tp_vols.append(rv)
                if np.isfinite(qv):
                    tp_qvs.append(qv)
            for s in fp_s:
                rv = float(rv_14d_df.iloc[b_idx][s])
                qv = float(qv_14d_df.iloc[b_idx][s])
                if np.isfinite(rv):
                    fp_vols.append(rv)
                if np.isfinite(qv):
                    fp_qvs.append(qv)

        if not overlaps:
            continue
        vol_ratio = (float(np.median(fp_vols)) / max(float(np.median(tp_vols)), 1e-9)) if (fp_vols and tp_vols) else None
        vol_p = float(stats.mannwhitneyu(fp_vols, tp_vols, alternative="greater")[1]) if (len(fp_vols) >= 5 and len(tp_vols) >= 5) else None
        qv_delta = _cliffs_delta(np.array(fp_qvs), np.array(tp_qvs)) if (len(fp_qvs) >= 5 and len(tp_qvs) >= 5) else None

        rec = {
            "factor": fname,
            "days_evaluated": len(overlaps),
            "mean_topk_overlap": round(float(np.mean(overlaps)), 4),
            "mean_jaccard": round(float(np.mean(jaccards)), 4),
            "fp_vs_tp_vol_median_ratio": round(vol_ratio, 3) if vol_ratio is not None else None,
            "fp_gt_tp_vol_p": round(vol_p, 6) if vol_p is not None else None,
            "fp_vs_tp_log_qv_cliffs_delta": round(qv_delta, 4) if qv_delta is not None else None,
        }
        factor_results.append(rec)
        fp_tp_vol_ratios[fname] = rec

    factor_results.sort(key=lambda r: (-r["mean_topk_overlap"], r["factor"]))
    tags: list[str] = []
    raw_m = fp_tp_vol_ratios.get("skip14_2")
    vol_m = fp_tp_vol_ratios.get("vol_adj_skip14_2")
    if raw_m and vol_m:
        vr = raw_m.get("fp_vs_tp_vol_median_ratio") or 1.0
        vp = raw_m.get("fp_gt_tp_vol_p")
        if vr >= 1.25 and (vp is None or vp < 0.05) and vol_m["mean_topk_overlap"] > raw_m["mean_topk_overlap"]:
            tags.append("FP_HIGH_VOL_OUTLIER_BIAS")

    return {
        "applicable": True,
        "rebalance_hour_utc": rebal_hr,
        "active_rebalance_days": len(rebal_days),
        "n_factors_tested": len(factor_results),
        "best_factor": factor_results[0]["factor"] if factor_results else None,
        "best_topk_overlap": factor_results[0]["mean_topk_overlap"] if factor_results else 0.0,
        "factor_ranking": factor_results,
        "root_cause_tags": tags,
    }


# ---------------------------------------------------------------------------
# Layer C: Two-Channel Cash-Switch Regime Classifier Auditor (`XS-V03-02`)
# ---------------------------------------------------------------------------


def audit_cash_regime_switch(
    positions: list[CanonicalPosition],
    market_ohlcv: dict[str, pd.DataFrame],
    dev_start_ms: int | None = None,
    dev_end_ms: int | None = None,
    rebalance_hour_utc: int | None = None,
    equity_curve: list[Any] | None = None,
) -> dict[str, Any]:
    """Audit exogenous (benchmark-agnostic) & endogenous cash-switch rules with strict `available_ts_ms <= rebalance_ts`.

    Invariants:
    - ZERO hardcoded `BTC` rule names (uses `bench_gt_sma20`, `bench_gt_sma50`, `bench_ret_7d_gt_0`, `universe_breadth_gt_50pct`).
    - Samples `y_active[d]` at `rebalance_ts + 1h` or `[rebalance_ts, rebalance_ts + 24h)`, NEVER hardcoded midday.
    - Every feature at day `d` uses ONLY completed market bars with `ts_ms + bar_ms <= rebalance_ts` and prior NAV `< rebalance_ts`,
      so perturbing day `d`'s market bars leaves `y_pred[d]` bit-for-bit identical!
    - Emits `UNDERPOWERED_REGIME_CLASSIFIER` when `n_cash_episodes < 4` OR `n_transitions < 6`.
    """
    if not positions or not market_ohlcv:
        return {"applicable": False, "reason": "missing_positions_or_market", "n_regime_rules_tested": 0}

    valid_pos = [
        p
        for p in positions
        if (dev_start_ms is None or p.open_ts_ms >= dev_start_ms)
        and (dev_end_ms is None or p.open_ts_ms < dev_end_ms)
    ]
    if not valid_pos:
        return {"applicable": False, "reason": "no_positions_in_window", "n_regime_rules_tested": 0}

    if rebalance_hour_utc is None:
        clk = _clock_regularity_forensics(valid_pos, [])
        if clk.get("dominant_utc_phase_hour") is not None:
            rebal_hr = int(round(float(clk["dominant_utc_phase_hour"]))) % 24
        else:
            hrs = [datetime.fromtimestamp(p.open_ts_ms / 1000.0, tz=timezone.utc).hour for p in valid_pos if p.open_ts_ms > 0]
            rebal_hr = Counter(hrs).most_common(1)[0][0] if hrs else 0
    else:
        rebal_hr = int(rebalance_hour_utc) % 24

    t_min = dev_start_ms if dev_start_ms is not None else min(p.open_ts_ms for p in valid_pos)
    t_max = (dev_end_ms - 1) if dev_end_ms is not None else max((p.close_ts_ms or p.open_ts_ms) for p in valid_pos)
    day0_ms = (int(t_min) // 86_400_000) * 86_400_000
    day1_ms = (int(t_max) // 86_400_000) * 86_400_000

    rebal_ts_list: list[int] = []
    y_active_list: list[int] = []
    cur = day0_ms
    while cur <= day1_ms:
        rts = cur + rebal_hr * 3_600_000
        if (dev_start_ms is None or rts >= dev_start_ms) and (dev_end_ms is None or rts < dev_end_ms):
            probe = rts + 3_600_000
            is_act = any(
                (p.open_ts_ms <= probe <= (p.close_ts_ms or (p.open_ts_ms + 86_400_000)))
                or (rts <= p.open_ts_ms < rts + 86_400_000)
                for p in valid_pos
            )
            rebal_ts_list.append(rts)
            y_active_list.append(1 if is_act else 0)
        cur += 86_400_000

    n_days = len(y_active_list)
    if n_days < 10:
        return {"applicable": False, "reason": "fewer_than_10_days", "n_regime_rules_tested": 0}

    y_active = np.array(y_active_list, dtype=int)
    n_transitions = int(np.sum(y_active[1:] != y_active[:-1]))
    # Count contiguous cash (y == 0) episodes
    n_cash_episodes = 0
    in_cash = False
    for v in y_active:
        if v == 0 and not in_cash:
            n_cash_episodes += 1
            in_cash = True
        elif v == 1:
            in_cash = False

    warnings_cs: list[str] = []
    underpowered = bool(n_cash_episodes < 4 or n_transitions < 6)
    if underpowered:
        warnings_cs.append("UNDERPOWERED_REGIME_CLASSIFIER")

    # Select benchmark symbol strictly by Dev quote volume (< dev_end_ms, ZERO hardcoded ticker!)
    trunc_mkt: dict[str, pd.DataFrame] = {}
    for sym, df in market_ohlcv.items():
        if df is None or df.empty:
            continue
        sub = df[df["ts_ms"] < dev_end_ms].reset_index(drop=True) if dev_end_ms is not None else df
        if not sub.empty:
            sub.attrs.update(df.attrs)
            trunc_mkt[sym] = sub

    bench_syms = select_dev_benchmarks(trunc_mkt, benchmarks_spec="auto", max_benchmarks=1)
    bench_sym = bench_syms[0] if bench_syms else None

    # Channel A: Strictly causal exogenous features (`available_ts_ms = ts_ms + bar_ms <= rts`!)
    rebal_df = pd.DataFrame({"rebal_ts": np.array(rebal_ts_list, dtype=np.int64)})
    rule_preds: dict[str, tuple[str, np.ndarray]] = {}

    if bench_sym is not None and bench_sym in trunc_mkt:
        bdf = trunc_mkt[bench_sym].sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        b_bar_sec = infer_bar_interval_sec(bdf)
        b_bar_ms = max(1_000, int(round(b_bar_sec * 1000.0)))
        bars_per_day = max(1, int(round(86_400.0 / max(b_bar_sec, 1.0))))
        c = bdf["close"].astype(float).clip(lower=1e-9)
        btbl = pd.DataFrame(
            {
                "available_ts_ms": bdf["ts_ms"].astype("int64") + b_bar_ms,
                "c": c,
                "sma20": c.rolling(max(2, 20 * bars_per_day), min_periods=max(2, 5 * bars_per_day)).mean(),
                "sma50": c.rolling(max(2, 50 * bars_per_day), min_periods=max(2, 10 * bars_per_day)).mean(),
                "ret7d": c / c.shift(max(1, 7 * bars_per_day)).clip(lower=1e-9) - 1.0,
            }
        ).sort_values("available_ts_ms")

        joined = pd.merge_asof(rebal_df, btbl, left_on="rebal_ts", right_on="available_ts_ms", direction="backward")
        matched = joined["available_ts_ms"].notna()
        if matched.any():
            assert bool((joined.loc[matched, "available_ts_ms"] <= joined.loc[matched, "rebal_ts"]).all()), (
                "Cash-switch Channel A causal join violated!"
            )
        rule_preds["bench_gt_sma20"] = ("exogenous", (joined["c"] > joined["sma20"]).fillna(True).astype(int).to_numpy())
        rule_preds["bench_gt_sma50"] = ("exogenous", (joined["c"] > joined["sma50"]).fillna(True).astype(int).to_numpy())
        rule_preds["bench_ret_7d_gt_0"] = ("exogenous", (joined["ret7d"] > 0.0).fillna(True).astype(int).to_numpy())

    # Universe breadth (strictly available_ts_ms <= rebal_ts across symbols)
    if len(trunc_mkt) >= 4:
        breadth_cols = []
        for sym, sdf in list(trunc_mkt.items())[:50]:
            if len(sdf) < 10 or sdf.attrs.get("series_type") == "probability_curve":
                continue
            s_ord = sdf.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
            s_sec = infer_bar_interval_sec(s_ord)
            s_ms = max(1_000, int(round(s_sec * 1000.0)))
            bpd = max(1, int(round(86_400.0 / max(s_sec, 1.0))))
            c = s_ord["close"].astype(float).clip(lower=1e-9)
            sma20 = c.rolling(max(2, 20 * bpd), min_periods=max(2, 5 * bpd)).mean()
            stbl = pd.DataFrame(
                {"available_ts_ms": s_ord["ts_ms"].astype("int64") + s_ms, "above": (c > sma20).astype(float)}
            ).sort_values("available_ts_ms")
            jm = pd.merge_asof(rebal_df, stbl, left_on="rebal_ts", right_on="available_ts_ms", direction="backward")
            breadth_cols.append(jm["above"].to_numpy(dtype=float))
        if breadth_cols:
            b_mat = np.column_stack(breadth_cols)
            with np.errstate(invalid="ignore"):
                b_mean = np.nanmean(b_mat, axis=1)
            rule_preds["universe_breadth_gt_50pct"] = ("exogenous", np.where(np.isfinite(b_mean), b_mean >= 0.50, True).astype(int))

    # Channel B: Endogenous prior-day realized/MTM NAV strictly < rebal_ts (zero same-day leakage!)
    nav_pts: list[tuple[int, float]] = []
    if equity_curve:
        for ep in equity_curve:
            v = ep.twr_index if ep.twr_index is not None else ep.equity_usd
            if v is not None and ep.timestamp_ms > 0:
                nav_pts.append((int(ep.timestamp_ms), float(v)))
    if len(nav_pts) < 5:
        # Fallback: strictly cumulative realized PnL of positions closed strictly < rebal_ts
        closed_sorted = sorted((p for p in valid_pos if p.close_ts_ms is not None), key=lambda p: int(p.close_ts_ms or 0))
        cum = 10_000.0
        for p in closed_sorted:
            cum += float(p.net_pnl_quote)
            nav_pts.append((int(p.close_ts_ms or p.open_ts_ms), cum))
    if len(nav_pts) >= 5:
        nav_df = pd.DataFrame(nav_pts, columns=["ts_ms", "nav"]).sort_values("ts_ms")
        # Strictly `< rebal_ts`: add +1 ms so merge_asof backward enforces nav_ts < rebal_ts strictly!
        nav_df["available_ts_ms"] = nav_df["ts_ms"].astype("int64") + 1
        nav_df["nav_sma10"] = nav_df["nav"].rolling(10, min_periods=3).mean()
        nav_df["nav_peak"] = nav_df["nav"].cummax()
        nav_df["nav_dd"] = (nav_df["nav"] - nav_df["nav_peak"]) / nav_df["nav_peak"].replace(0.0, np.nan)
        j_nav = pd.merge_asof(rebal_df, nav_df, left_on="rebal_ts", right_on="available_ts_ms", direction="backward")
        rule_preds["prior_nav_gt_sma10"] = ("endogenous", (j_nav["nav"] >= j_nav["nav_sma10"]).fillna(True).astype(int).to_numpy())
        rule_preds["prior_dd_gt_neg5pct"] = ("endogenous", (j_nav["nav_dd"] > -0.05).fillna(True).astype(int).to_numpy())

    # Score all 0-DOF canonical rules
    rule_scores: list[dict[str, Any]] = []
    preds_map: dict[str, list[int]] = {}
    for rname, (channel, y_pred) in rule_preds.items():
        tp = int(((y_pred == 1) & (y_active == 1)).sum())
        tn = int(((y_pred == 0) & (y_active == 0)).sum())
        fp = int(((y_pred == 1) & (y_active == 0)).sum())
        fn = int(((y_pred == 0) & (y_active == 1)).sum())
        tpr = tp / max(1, tp + fn)
        tnr = tn / max(1, tn + fp)
        bal_acc = 0.5 * (tpr + tnr)
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den > 0 else 0.0
        rule_scores.append(
            {
                "rule": rname,
                "channel": channel,
                "balanced_accuracy": round(bal_acc, 4),
                "f1": round(f1, 4),
                "mcc": round(mcc, 4),
                "accuracy": round((tp + tn) / max(1, n_days), 4),
            }
        )
        preds_map[rname] = [int(x) for x in y_pred.tolist()]

    rule_scores.sort(key=lambda r: (-r["balanced_accuracy"], -r["mcc"], r["rule"]))
    return {
        "applicable": True,
        "rebalance_hour_utc": rebal_hr,
        "days_evaluated": n_days,
        "active_days": int(y_active.sum()),
        "cash_days": int((y_active == 0).sum()),
        "n_cash_episodes": n_cash_episodes,
        "n_transitions": n_transitions,
        "underpowered": underpowered,
        "dof_policy": "zero_dof_canonical_only" if underpowered else "canonical_plus_bounded_combination",
        "benchmark_symbol_used": bench_sym,
        "n_regime_rules_tested": len(rule_scores),
        "best_rule": rule_scores[0] if rule_scores else None,
        "rules": rule_scores,
        "predictions": preds_map,
        "warnings": warnings_cs,
    }


def _extract_target_daily_series(
    bundle: LedgerBundle,
    real_positions: list[CanonicalPosition],
    eval_start_ms: int,
    eval_end_ms: int,
) -> tuple[pd.Series, pd.Series]:
    """Return `(target_mtm_daily_pnl_or_ret, target_closed_daily_pnl)` indexed by `YYYY-MM-DD` UTC."""
    # Closed-trade daily PnL strictly by close_ts_ms
    closed_by_day: dict[str, float] = defaultdict(float)
    for p in real_positions:
        if p.close_ts_ms is not None and eval_start_ms <= p.open_ts_ms < eval_end_ms:
            closed_by_day[utc_day_str(int(p.close_ts_ms))] += float(p.net_pnl_quote)
    closed_ser = pd.Series(closed_by_day, dtype=float).sort_index() if closed_by_day else pd.Series(dtype=float)

    # Prefer platform MTM ROI chart if present; else reconstruct daily MTM equity from positions + OHLCV; else daily TWR
    mtm_ser = pd.Series(dtype=float)
    pcharts = (bundle.metadata or {}).get("platform_charts") or {}
    roi_series = pcharts.get("ROI_90D") or pcharts.get("ROI_180D") or pcharts.get("ROI_30D")
    if isinstance(roi_series, list) and len(roi_series) >= 5:
        pts = [
            (int(pt["dateTime"]), 1.0 + float(pt["value"]) / 100.0)
            for pt in roi_series
            if pt.get("dateTime") is not None and pt.get("value") is not None
            and eval_start_ms <= int(pt["dateTime"]) < eval_end_ms
        ]
        if len(pts) >= 5:
            pdf = pd.DataFrame(pts, columns=["ts_ms", "nav"]).sort_values("ts_ms")
            pdf["day"] = [utc_day_str(int(t)) for t in pdf["ts_ms"]]
            mtm_ser = pdf.groupby("day")["nav"].last().pct_change().dropna()

    if mtm_ser.empty and bundle.market_ohlcv and real_positions:
        # Reconstruct true daily EOD MTM PnL across real positions using OHLCV close prices!
        day0_ms = (eval_start_ms // 86_400_000) * 86_400_000
        day1_ms = ((eval_end_ms - 1) // 86_400_000) * 86_400_000
        eod_days: list[tuple[str, int]] = []
        c_ms = day0_ms
        while c_ms <= day1_ms:
            eod_days.append((utc_day_str(c_ms), c_ms + 86_400_000 - 1))
            c_ms += 86_400_000

        sym_day_close: dict[str, dict[str, float]] = {}
        for sym, df in bundle.market_ohlcv.items():
            if df is None or df.empty:
                continue
            sub = df[df["ts_ms"] < eval_end_ms]
            if sub.empty:
                continue
            d_str = pd.to_datetime(sub["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
            sym_day_close[sym] = pd.Series(sub["close"].to_numpy(dtype=float), index=d_str).groupby(level=0).last().to_dict()

        cum_mtm: list[tuple[str, float]] = []
        for d_str, d_end in eod_days:
            tot = 0.0
            for p in real_positions:
                if p.open_ts_ms > d_end:
                    continue
                if p.close_ts_ms is not None and p.close_ts_ms <= d_end:
                    tot += float(p.net_pnl_quote)
                else:
                    px_map = sym_day_close.get(p.canonical_symbol) or {}
                    px = px_map.get(d_str)
                    if px is not None and px > 0 and p.avg_entry_price > 0:
                        qty = p.max_qty if p.max_qty > 0 else (p.peak_notional_usd / p.avg_entry_price)
                        tot += p.signed_dir * qty * (px - p.avg_entry_price)
            cum_mtm.append((d_str, tot))
        if len(cum_mtm) >= 5:
            s_cum = pd.Series([v for _, v in cum_mtm], index=[d for d, _ in cum_mtm], dtype=float)
            mtm_ser = s_cum.diff().fillna(s_cum.iloc[0])

    if mtm_ser.empty and bundle.equity_curve:
        _, daily_rets, _, _, _ = extract_windowed_daily_twr(bundle)
        if not daily_rets.empty:
            mtm_ser = pd.Series(
                daily_rets.to_numpy(dtype=float),
                index=[d.strftime("%Y-%m-%d") for d in daily_rets.index],
            )

    return mtm_ser, closed_ser


def _render_gap_diagnosis_md(doc: dict[str, Any]) -> str:
    lines: list[str] = ["# Gap Diagnosis Report"]
    if doc.get("refit_prohibited"):
        lines.extend(["", "> **SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS — DO NOT REFIT**", ""])
    lines.extend(
        [
            f"- **Eval Tag**: `{doc['eval_tag']}` | **Refit Prohibited**: `{doc['refit_prohibited']}`",
            f"- **Replication Verdict**: **`{doc['replication_verdict']}`**",
            f"- **Root Cause Tags**: `{', '.join(doc.get('root_cause_tags') or []) or 'None'}`",
            f"- **Window**: `{doc['window']['eval_start_ms']}..{doc['window']['eval_end_ms']}` (covered symbols: `{doc['window']['covered_symbols']}`, coverage `{doc['window']['symbol_coverage_ratio']:.1%}`)",
            "",
            "## Behavioral Fidelity & EOD MTM vs Closed-Trade Scorecard",
            f"- `{json.dumps(doc['behavioral_fidelity'])}`",
            "",
            "## Event Matching (Pre-Window Quarantined: "
            f"`{doc['event_matching']['unobserved_pre_window_count']}`)",
        ]
    )
    for tol_k, m in (doc["event_matching"].get("tolerances") or {}).items():
        lines.append(
            f"- `{tol_k}`: TP={m['tp_sim']}, FP={m['fp_sim']}, FN={m['fn_real']} | P={m['precision']:.1%}, R={m['recall']:.1%}, F1={m['f1']:.1%} | FP subtypes={m['fp_subtypes']}"
        )
    if doc.get("candidate_filters"):
        lines.extend(["", "## Candidate Declarative Filters (Dev-Only LOSO Shortlist)"])
        for cf in doc["candidate_filters"]:
            lines.append(
                f"- `{cf['direction']}` `{cf['feature']} {cf['op']} {cf['threshold']}` "
                f"(fdr_q={cf['fdr_q']}, delta={cf['cliffs_delta']}, subperiods={cf['subperiod_consistent']}/{cf['subperiod_tested']})"
            )
    if doc.get("xs_overlap_audit"):
        lines.extend(["", "## Cross-Sectional Factor Top-K Overlap Audit", f"- `{json.dumps(doc['xs_overlap_audit'])}`"])
    if doc.get("cash_switch_audit"):
        cs_compact = {k: v for k, v in doc["cash_switch_audit"].items() if k != "predictions"}
        lines.extend(["", "## Two-Channel Cash-Switch Regime Audit", f"- `{json.dumps(cs_compact)}`"])
        if doc.get("recommended_cash_regime_rule"):
            lines.append(f"- **Recommended Causal Cash-Regime Rule**: `{doc['recommended_cash_regime_rule']}`")
    return "\n".join(lines) + "\n"


def run_gap_diagnosis(
    ledger_or_pkg_dir: str | Path,
    market_dir: str | Path,
    dev_end: str | int,
    sim_path: str | Path | None = None,
    dev_start: str | int | None = None,
    eval_tag: str = "DEV",
    match_tol_min: int = 60,
    match_tol_hours: list[float] | None = None,
    universe_top_n: int = 80,
    rebalance_hour_utc: int | None = None,
    n_subperiods: int = 3,
    fdr_alpha: float = 0.05,
    max_clauses: int = 3,
    virgin_manifest: str | Path | None = None,
    trial_ledger_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    bundle_override: LedgerBundle | None = None,
) -> dict[str, Any]:
    """Run unified 4-layer Dev-only Gap Diagnosis with hard Virgin Lockbox Barrier & SPENT_DIAGNOSTIC refit ban."""
    dev_end_ms = parse_timestamp_ms(dev_end)
    if dev_end_ms is None or dev_end_ms <= 0:
        raise ValueError(f"Invalid --dev-end timestamp: {dev_end!r}")
    dev_start_ms = parse_timestamp_ms(dev_start) if dev_start is not None else None

    raw_tag = (eval_tag or "DEV").strip().upper()
    if raw_tag not in ("DEV", "SPENT_DIAGNOSTIC", "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS"):
        raise ValueError(f"Unsupported diagnose-gap --eval-tag: {eval_tag!r} (allowed: DEV, SPENT_DIAGNOSTIC)")
    is_spent = raw_tag != "DEV"
    watermark_tag = "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS" if is_spent else "DEV"

    in_path = Path(ledger_or_pkg_dir)
    sim_p = Path(sim_path) if sim_path is not None else None
    vm_p = Path(virgin_manifest) if virgin_manifest is not None else None

    # HARD GUARD 1: Virgin Lockbox Barrier — checked BEFORE touching disk or creating out_dir! (`VETO #12`)
    virgin_start_ms, virgin_src = _find_registered_virgin_start_ms(in_path, sim_p, vm_p)
    if virgin_start_ms is not None and dev_end_ms >= virgin_start_ms:
        raise VirginLockboxBarrierError(
            f"VIRGIN LOCKBOX BARRIER VIOLATION: dev_end_ms={dev_end_ms} >= registered "
            f"virgin_start_ts_ms={virgin_start_ms} (from {virgin_src}). Aborting with ZERO files written."
        )

    # Load market context & real ledger bundle strictly truncated < dev_end_ms
    ctx = load_local_market_context(market_dir, enforce_manifest_cutoff=False)
    trunc_ohlcv: dict[str, pd.DataFrame] = {}
    for sym, df in ctx["ohlcv"].items():
        if df is not None and not df.empty:
            sub = df[df["ts_ms"] < dev_end_ms].reset_index(drop=True)
            if not sub.empty:
                sub.attrs.update(df.attrs)
                trunc_ohlcv[sym] = sub
    trunc_funding = {
        sym: fdf[fdf["funding_time_ms"] < dev_end_ms].reset_index(drop=True)
        for sym, fdf in (ctx.get("funding") or {}).items()
        if fdf is not None and not fdf.empty
    }
    trunc_oi = {
        sym: odf[odf["ts_ms"] < dev_end_ms].reset_index(drop=True)
        for sym, odf in (ctx.get("oi") or {}).items()
        if odf is not None and not odf.empty
    }

    if bundle_override is not None:
        bundle = bundle_override
    else:
        bundle = load_ledger(in_path, market_dir=market_dir, until=dev_end_ms, enforce_manifest_cutoff=False)
    if not bundle.market_ohlcv:
        bundle.market_ohlcv = trunc_ohlcv

    # Determine eval window [eval_start_ms, eval_end_ms)
    real_before_end = [p for p in bundle.positions if int(p.open_ts_ms) < dev_end_ms]
    if dev_start_ms is None:
        eval_start_ms = min((int(p.open_ts_ms) for p in real_before_end), default=0)
    else:
        eval_start_ms = int(dev_start_ms)
    eval_end_ms = int(dev_end_ms)
    real_in_win = [p for p in real_before_end if eval_start_ms <= int(p.open_ts_ms) < eval_end_ms]

    # Load simulated trades, optional daily_mtm_equity.csv & optional daily_holdings.json
    sim_trades_all: list[dict[str, Any]] = []
    sim_daily_df = pd.DataFrame()
    sim_daily_holdings: dict[str, Any] | None = None
    if sim_p is not None:
        if sim_p.is_dir():
            st_file = sim_p / "sim_trades.json"
            dm_file = sim_p / "daily_mtm_equity.csv"
            dh_file = sim_p / "daily_holdings.json"
        else:
            st_file = sim_p
            dm_file = sim_p.parent / "daily_mtm_equity.csv"
            dh_file = sim_p.parent / "daily_holdings.json"
        if st_file.exists():
            sim_trades_all = json.loads(st_file.read_text(encoding="utf-8"))
        if dm_file.exists():
            sim_daily_df = pd.read_csv(dm_file)
        if dh_file.exists():
            try:
                sim_daily_holdings = json.loads(dh_file.read_text(encoding="utf-8"))
            except Exception:
                sim_daily_holdings = None

    # STRICT PRE-WINDOW QUARANTINE (`XM-V03-01`, Test #15): never mislabel pre-window sim trades as FP!
    unobserved_pre_window = [t for t in sim_trades_all if int(t["open_ts_ms"]) < eval_start_ms]
    sim_in_win = [t for t in sim_trades_all if eval_start_ms <= int(t["open_ts_ms"]) < eval_end_ms]

    real_syms = {p.canonical_symbol for p in real_in_win}
    covered_syms = {s for s in real_syms if lookup_market_df(trunc_ohlcv, s) is not None}
    sym_cov_ratio = len(covered_syms) / max(1, len(real_syms))

    # --- Layer A: Event Matching & Causal Feature Separation ---
    tol_specs: list[tuple[str, int]] = [(f"{int(match_tol_min)}m", int(match_tol_min) * 60_000)]
    for h_val in (match_tol_hours or []):
        lbl = f"{int(h_val)}h" if float(h_val).is_integer() else f"{h_val}h"
        if lbl not in {k for k, _ in tol_specs}:
            tol_specs.append((lbl, int(round(float(h_val) * 3_600_000))))

    tol_results: dict[str, Any] = {}
    primary_match: dict[str, Any] | None = None
    for idx_t, (tol_lbl, tol_ms) in enumerate(tol_specs):
        m_res = _match_events_at_tolerance(sim_in_win, real_in_win, tol_ms)
        if idx_t == 0:
            primary_match = m_res
        tol_results[tol_lbl] = {k: v for k, v in m_res.items() if not k.startswith("_")}

    # Precompute strictly causal feature tables per symbol (strictly < eval_end_ms!)
    bench_syms = select_dev_benchmarks(trunc_ohlcv, benchmarks_spec="auto", max_benchmarks=1)
    benchmark_dfs = [(bs, trunc_ohlcv[bs]) for bs in bench_syms if bs in trunc_ohlcv]
    feat_cache: dict[str, tuple[np.ndarray, pd.DataFrame]] = {}
    all_feat_names: set[str] = set()
    needed_syms = {p.canonical_symbol for p in real_in_win} | {str(t["symbol"]) for t in sim_in_win}
    for sym in sorted(needed_syms):
        df = lookup_market_df(trunc_ohlcv, sym)
        if df is None or len(df) < 10:
            continue
        feats = build_causal_features(
            df,
            funding_df=lookup_market_df(trunc_funding, sym),
            oi_df=lookup_market_df(trunc_oi, sym),
            benchmark_dfs=benchmark_dfs or None,
            symbol=sym,
        )
        ts_a = feats["ts_ms"].to_numpy(dtype=np.int64)
        feat_cache[sym] = (ts_a, feats)
        for col in feats.columns:
            if col != "ts_ms":
                all_feat_names.add(col)

    sorted_feat_names = sorted(all_feat_names)

    def _lookup_causal_row(sym: str, open_ts: int) -> dict[str, float]:
        item = feat_cache.get(sym)
        if item is None:
            return {}
        ts_a, feats = item
        pos_i = int(np.searchsorted(ts_a, open_ts, side="right")) - 1
        if pos_i < 0 or pos_i >= len(ts_a):
            return {}
        row_vals = feats.iloc[pos_i]
        return {c: float(row_vals[c]) for c in feats.columns if c != "ts_ms"}

    matched_sim_idx = primary_match["_matched_sim_idx"] if primary_match else set()
    matched_real_idx = primary_match["_matched_real_idx"] if primary_match else set()
    phantom_sim_idx = primary_match["_phantom_sim_idx"] if primary_match else set()

    tp_rows: list[dict[str, Any]] = []
    fp_rows: list[dict[str, Any]] = []
    phantom_rows: list[dict[str, Any]] = []
    fn_rows: list[dict[str, Any]] = []
    sim_feat_rows: list[dict[str, Any]] = []

    for si, st in enumerate(sim_in_win):
        feat_ts = int(st.get("arm_ts_ms") or st["open_ts_ms"])
        rec = {
            "ts_ms": int(st["open_ts_ms"]),
            "arm_ts_ms": feat_ts,
            "direction": str(st["direction"]).upper(),
            "mae_pct": float(st.get("mae_pct") or 0.0),
            "net_pnl_usd": float(st.get("net_pnl_usd") or 0.0),
            "features": _lookup_causal_row(str(st["symbol"]), feat_ts),
        }
        sim_feat_rows.append(rec)
        if si in matched_sim_idx:
            tp_rows.append(rec)
        else:
            fp_rows.append(rec)
            if si in phantom_sim_idx:
                phantom_rows.append(rec)

    for ri, rp in enumerate(real_in_win):
        if ri not in matched_real_idx:
            fn_rows.append(
                {
                    "ts_ms": int(rp.open_ts_ms),
                    "direction": rp.direction.upper(),
                    "features": _lookup_causal_row(rp.canonical_symbol, int(rp.open_ts_ms)),
                }
            )

    tp_vs_fp_pooled = _compare_feature_groups(tp_rows, fp_rows, sorted_feat_names, n_subperiods=n_subperiods)
    tp_vs_phantom = _compare_feature_groups(tp_rows, phantom_rows, sorted_feat_names, n_subperiods=n_subperiods)
    tp_vs_fn = _compare_feature_groups(tp_rows, fn_rows, sorted_feat_names, n_subperiods=n_subperiods)

    tp_vs_fp_by_dir: dict[str, list[dict[str, Any]]] = {"LONG": [], "SHORT": []}
    residual_sleeve_audit: dict[str, dict[str, Any]] = {}
    root_cause_tags: list[str] = []

    for d_name in ("LONG", "SHORT"):
        d_tp = [r for r in tp_rows if r["direction"] == d_name]
        d_fp = [r for r in fp_rows if r["direction"] == d_name]
        d_real_n = sum(1 for p in real_in_win if p.direction.upper() == d_name)
        d_sep = _compare_feature_groups(d_tp, d_fp, sorted_feat_names, n_subperiods=n_subperiods)
        tp_vs_fp_by_dir[d_name] = d_sep[:10]
        d_fdr_hits = sum(1 for r in d_sep if r["fdr_q"] < 0.10 and abs(r["cliffs_delta"]) >= 0.15)
        if d_real_n > 0 or len(d_tp) > 0 or len(d_fp) > 0:
            unobs = (len(d_tp) < 10) or (d_fdr_hits == 0)
            residual_sleeve_audit[d_name] = {
                "status": "DIRECTION_SLEEVE_UNOBSERVABLE" if unobs else "OBSERVABLE_SLEEVE",
                "real_positions": d_real_n,
                "n_tp": len(d_tp),
                "n_fp": len(d_fp),
                "fdr_q10_hits": d_fdr_hits,
            }
            if unobs:
                if "DIRECTION_SLEEVE_UNOBSERVABLE" not in root_cause_tags:
                    root_cause_tags.append("DIRECTION_SLEEVE_UNOBSERVABLE")
                tag_d = f"DIRECTION_SLEEVE_UNOBSERVABLE_{d_name}"
                if tag_d not in root_cause_tags:
                    root_cause_tags.append(tag_d)

    # High-MAE vs Low-MAE and Winners vs Losers among simulated trades
    high_mae_sep: list[dict[str, Any]] = []
    win_lose_sep: list[dict[str, Any]] = []
    if len(sim_feat_rows) >= 12:
        maes = np.array([r["mae_pct"] for r in sim_feat_rows], dtype=float)
        q75 = float(np.percentile(maes, 75))
        hi_m = [r for r in sim_feat_rows if r["mae_pct"] >= q75 and q75 > 0]
        lo_m = [r for r in sim_feat_rows if r["mae_pct"] < q75]
        high_mae_sep = _compare_feature_groups(hi_m, lo_m, sorted_feat_names, n_subperiods=n_subperiods)[:10]

        win_r = [r for r in sim_feat_rows if r["net_pnl_usd"] > 0]
        los_r = [r for r in sim_feat_rows if r["net_pnl_usd"] <= 0]
        win_lose_sep = _compare_feature_groups(win_r, los_r, sorted_feat_names, n_subperiods=n_subperiods)[:10]

    # Candidate declarative filters: STRICTLY suppressed (`[]`) whenever SPENT_DIAGNOSTIC (`VETO #12`)!
    candidate_filters: list[dict[str, Any]] = []
    rejected_overpruning_filters: list[dict[str, Any]] = []
    if not is_spent:
        candidate_filters = _build_orthogonality_loso_shortlist(
            tp_rows,
            fp_rows,
            tp_vs_fp_pooled,
            fdr_alpha=fdr_alpha,
            n_subperiods=n_subperiods,
            max_clauses=max_clauses,
            direction="BOTH",
            n_real_dev_positions=len(real_in_win),
            rejected_out=rejected_overpruning_filters,
        )

    # --- Layer B: Cross-Sectional Factor Top-K Overlap Audit ---
    xs_audit: dict[str, Any] | None = None
    if len(trunc_ohlcv) >= 5 and len(real_syms) >= 4:
        xs_audit = audit_xs_selection(
            real_in_win,
            trunc_ohlcv,
            funding_map=trunc_funding,
            manifest=ctx.get("manifest"),
            dev_start_ms=eval_start_ms,
            dev_end_ms=eval_end_ms,
            universe_top_n=universe_top_n,
            rebalance_hour_utc=rebalance_hour_utc,
        )
        if xs_audit.get("applicable"):
            for tg in xs_audit.get("root_cause_tags") or []:
                if tg not in root_cause_tags:
                    root_cause_tags.append(tg)
    if sim_daily_holdings and isinstance(sim_daily_holdings, dict) and real_in_win:
        # Compute direct daily sim-vs-real holdings overlap from persisted `daily_holdings.json` (`VETO-04`)
        real_by_day: dict[str, set[str]] = defaultdict(set)
        for p in real_in_win:
            d0 = (int(p.open_ts_ms) // 86_400_000) * 86_400_000
            d1 = (int(p.close_ts_ms or p.open_ts_ms) // 86_400_000) * 86_400_000
            cd = d0
            while cd <= d1 and cd < eval_end_ms:
                if cd >= eval_start_ms - 86_400_000:
                    real_by_day[utc_day_str(cd)].add(p.canonical_symbol)
                cd += 86_400_000
        day_overlaps: list[float] = []
        day_jaccards: list[float] = []
        for d_str, r_set in sorted(real_by_day.items()):
            sh = sim_daily_holdings.get(d_str)
            if not isinstance(sh, dict) or not r_set:
                continue
            s_set = set(sh.get("longs") or []) | set(sh.get("shorts") or [])
            day_overlaps.append(len(s_set & r_set) / max(1, len(r_set)))
            day_jaccards.append(len(s_set & r_set) / max(1, len(s_set | r_set)))
        if day_overlaps:
            if xs_audit is None:
                xs_audit = {"applicable": True, "n_factors_tested": 0, "best_topk_overlap": 0.0, "factor_ranking": [], "root_cause_tags": []}
            xs_audit["sim_holdings_overlap"] = {
                "days_evaluated": len(day_overlaps),
                "mean_symbol_recall": round(float(np.mean(day_overlaps)), 4),
                "mean_symbol_jaccard": round(float(np.mean(day_jaccards)), 4),
            }

    # --- Layer C: Two-Channel Cash-Switch Regime Audit ---
    cash_audit: dict[str, Any] | None = None
    recommended_cash_regime_rule: str | None = None
    endogenous_regime_advisory: str | None = None
    span_days = (eval_end_ms - eval_start_ms) / 86_400_000.0
    if span_days >= 14.0 and trunc_ohlcv and real_in_win:
        cash_audit = audit_cash_regime_switch(
            real_in_win,
            trunc_ohlcv,
            dev_start_ms=eval_start_ms,
            dev_end_ms=eval_end_ms,
            rebalance_hour_utc=rebalance_hour_utc,
            equity_curve=bundle.equity_curve,
        )
        if cash_audit.get("applicable"):
            for w in cash_audit.get("warnings") or []:
                if w not in root_cause_tags:
                    root_cause_tags.append(w)
            # Surface strictly kernel-executable exogenous rule (`CAUSAL_CASH_REGIME_RULES`) in `recommended_cash_regime_rule` (`VETO-2D-02`)
            if not is_spent and not cash_audit.get("underpowered"):
                rules_c = cash_audit.get("rules") or []
                exog_qual = [
                    r for r in rules_c if r.get("rule") in CAUSAL_CASH_REGIME_RULES and float(r.get("balanced_accuracy", 0.0)) >= 0.60
                ]
                if exog_qual:
                    recommended_cash_regime_rule = str(exog_qual[0]["rule"])
                endo_qual = [
                    r for r in rules_c if r.get("channel") == "endogenous" and float(r.get("balanced_accuracy", 0.0)) >= 0.60
                ]
                if endo_qual:
                    endogenous_regime_advisory = str(endo_qual[0]["rule"])

    # --- Layer D: Behavioral Fidelity & EOD MTM vs Closed-Trade Scorecard ---
    real_active_days = {utc_day_str(int(p.open_ts_ms)) for p in real_in_win}
    sim_active_days = {utc_day_str(int(t["open_ts_ms"])) for t in sim_in_win}
    if not sim_daily_df.empty and "active_positions_count" in sim_daily_df.columns:
        sim_active_days |= set(
            sim_daily_df.loc[sim_daily_df["active_positions_count"] > 0, "date_utc"].astype(str).to_list()
        )
    if isinstance(sim_daily_holdings, dict):
        sim_active_days |= {str(d) for d, h in sim_daily_holdings.items() if isinstance(h, dict) and h.get("active")}
    all_days_union = real_active_days | sim_active_days
    active_day_jaccard = len(real_active_days & sim_active_days) / max(1, len(all_days_union))

    day_start_dt = pd.to_datetime(eval_start_ms, unit="ms", utc=True).floor("D")
    day_end_dt = pd.to_datetime(max(eval_start_ms, eval_end_ms - 1), unit="ms", utc=True).floor("D")
    all_cal_days = [d.strftime("%Y-%m-%d") for d in pd.date_range(day_start_dt, day_end_dt, freq="D", tz="UTC")]
    if all_cal_days:
        matches_day = sum(1 for d in all_cal_days if (d in real_active_days) == (d in sim_active_days))
        active_day_acc = matches_day / len(all_cal_days)
    else:
        active_day_acc = 0.0

    sim_syms = {str(t["symbol"]) for t in sim_in_win}
    sym_jaccard = len(real_syms & sim_syms) / max(1, len(real_syms | sim_syms))
    tot_real_ntl = sum(max(0.0, float(p.peak_notional_usd)) for p in real_in_win)
    cov_real_ntl = sum(max(0.0, float(p.peak_notional_usd)) for p in real_in_win if p.canonical_symbol in sim_syms)
    ntl_w_sym_cov = cov_real_ntl / max(tot_real_ntl, 1e-9) if tot_real_ntl > 0 else 0.0

    real_long_share = sum(1 for p in real_in_win if p.direction.upper() == "LONG") / max(1, len(real_in_win))
    sim_long_share = sum(1 for t in sim_in_win if str(t["direction"]).upper() == "LONG") / max(1, len(sim_in_win))
    dir_mix_diff = abs(real_long_share - sim_long_share)

    # EOD MTM vs Closed-Trade daily PnL correlation
    target_mtm_ser, target_closed_ser = _extract_target_daily_series(bundle, real_in_win, eval_start_ms, eval_end_ms)
    mtm_r: float | None = None
    mtm_rho: float | None = None
    closed_r: float | None = None
    if not sim_daily_df.empty and "date_utc" in sim_daily_df.columns:
        sim_mtm_col = "daily_mtm_pnl" if "daily_mtm_pnl" in sim_daily_df.columns else "daily_mtm_ret"
        sim_mtm_ser = pd.Series(
            pd.to_numeric(sim_daily_df[sim_mtm_col], errors="coerce").to_numpy(dtype=float),
            index=sim_daily_df["date_utc"].astype(str).to_list(),
        ).dropna()
        if not target_mtm_ser.empty and len(sim_mtm_ser) >= 4:
            j_mtm = pd.concat([target_mtm_ser.rename("t"), sim_mtm_ser.rename("s")], axis=1, sort=True).dropna()
            if len(j_mtm) >= 4 and float(j_mtm["t"].std()) > 1e-12 and float(j_mtm["s"].std()) > 1e-12:
                mtm_r = round(float(stats.pearsonr(j_mtm["t"], j_mtm["s"])[0]), 4)
                mtm_rho = round(float(stats.spearmanr(j_mtm["t"], j_mtm["s"])[0]), 4)

        if "realized_daily_pnl" in sim_daily_df.columns and not target_closed_ser.empty:
            sim_cl_ser = pd.Series(
                pd.to_numeric(sim_daily_df["realized_daily_pnl"], errors="coerce").to_numpy(dtype=float),
                index=sim_daily_df["date_utc"].astype(str).to_list(),
            ).dropna()
            j_cl = pd.concat([target_closed_ser.rename("t"), sim_cl_ser.rename("s")], axis=1, sort=True).fillna(0.0)
            if len(j_cl) >= 4 and float(j_cl["t"].std()) > 1e-12 and float(j_cl["s"].std()) > 1e-12:
                closed_r = round(float(stats.pearsonr(j_cl["t"], j_cl["s"])[0]), 4)

    mtm_vs_closed_lag_warn = bool(
        mtm_r is not None
        and closed_r is not None
        and mtm_r >= 0.40
        and (mtm_r - closed_r) >= 0.25
    )

    def _geom_metrics(items: list[tuple[float, float]]) -> tuple[float | None, float | None]:
        wins = [(p, h) for p, h in items if p > 0]
        losses = [(p, h) for p, h in items if p < 0]
        htar = (
            round(float(np.median([h for _, h in wins]) / max(float(np.median([h for _, h in losses])), 1.0)), 3)
            if (wins and losses)
            else None
        )
        payoff = (
            round(float(np.mean([p for p, _ in wins]) / max(float(np.mean([abs(p) for p, _ in losses])), 1e-9)), 3)
            if (wins and losses)
            else None
        )
        return htar, payoff

    t_htar, t_payoff = _geom_metrics(
        [(float(p.net_pnl_quote), float(p.hold_duration_sec or 0.0)) for p in real_in_win if p.close_ts_ms is not None]
    )
    s_htar, s_payoff = _geom_metrics(
        [
            (float(t["net_pnl_usd"]), max(0.0, (int(t["close_ts_ms"]) - int(t["open_ts_ms"])) / 1000.0))
            for t in sim_in_win
        ]
    )

    # Archetype-neutral 3-class Replication Verdict (`QS-V03-03`, Section 5.5)
    primary_f1 = float(primary_match["f1"]) if primary_match else 0.0
    xs_top_ov = float(xs_audit["best_topk_overlap"]) if (xs_audit and xs_audit.get("applicable")) else 0.0
    if (primary_f1 >= 0.55 or (xs_top_ov >= 0.55 and active_day_jaccard >= 0.70)) and (mtm_r is None or mtm_r >= 0.50):
        verdict = "EXACT_SYSTEMATIC_CLONE"
    elif (
        (mtm_r is not None and mtm_r >= 0.45)
        or (mtm_rho is not None and mtm_rho >= 0.45)
        or active_day_jaccard >= 0.55
        or sym_jaccard >= 0.40
        or ntl_w_sym_cov >= 0.50
        or xs_top_ov >= 0.35
    ):
        verdict = "BEHAVIORAL_SKELETON_WITH_RESIDUAL_GAP"
    else:
        verdict = "UNREPLICATED_OR_SPURIOUS"

    doc: dict[str, Any] = {
        "schema": "rea-quant-gap-diagnosis/1",
        "eval_tag": watermark_tag,
        "watermark_banner": "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS — DO NOT REFIT" if is_spent else None,
        "refit_prohibited": is_spent,
        "window": {
            "eval_start_ms": eval_start_ms,
            "eval_end_ms": eval_end_ms,
            "covered_symbols": len(covered_syms),
            "symbol_coverage_ratio": round(sym_cov_ratio, 4),
        },
        "event_matching": {
            "unobserved_pre_window_count": len(unobserved_pre_window),
            "tolerances": tol_results,
        },
        "behavioral_fidelity": {
            "active_day_match_accuracy": round(active_day_acc, 4),
            "active_day_jaccard": round(active_day_jaccard, 4),
            "symbol_jaccard": round(sym_jaccard, 4),
            "notional_weighted_symbol_coverage": round(ntl_w_sym_cov, 4),
            "direction_mix_abs_diff": round(dir_mix_diff, 4),
            "mtm_daily_pnl_pearson_r": mtm_r,
            "mtm_daily_pnl_spearman_rho": mtm_rho,
            "closed_daily_pnl_pearson_r": closed_r,
            "mtm_vs_closed_lag_warning": mtm_vs_closed_lag_warn,
            "geometry": {
                "target_htar": t_htar,
                "sim_htar": s_htar,
                "target_payoff": t_payoff,
                "sim_payoff": s_payoff,
            },
        },
        "causal_feature_separation": {
            "tp_vs_fp_pooled": tp_vs_fp_pooled[:15],
            "tp_vs_fp_by_direction": tp_vs_fp_by_dir,
            "tp_vs_phantom_fp": tp_vs_phantom[:15],
            "tp_vs_fn": tp_vs_fn[:15],
            "high_mae_vs_low_mae": high_mae_sep,
            "winners_vs_losers": win_lose_sep,
        },
        "candidate_filters": candidate_filters,
        "rejected_overpruning_filters": rejected_overpruning_filters,
        "xs_overlap_audit": xs_audit,
        "cash_switch_audit": (
            {k: v for k, v in cash_audit.items() if k != "predictions"}
            if isinstance(cash_audit, dict)
            else None
        ),
        "recommended_cash_regime_rule": recommended_cash_regime_rule,
        "endogenous_regime_advisory": endogenous_regime_advisory,
        "residual_sleeve_audit": residual_sleeve_audit,
        "root_cause_tags": root_cause_tags,
        "replication_verdict": verdict,
    }

    # Persist outputs ONLY after passing Virgin Lockbox Barrier
    out_root = Path(out_dir) if out_dir else (in_path / "gap_diagnosis" if in_path.is_dir() else in_path.parent / "gap_diagnosis")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "gap_diagnosis.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_root / "gap_diagnosis.md").write_text(_render_gap_diagnosis_md(doc), encoding="utf-8")

    # Log diagnostic search budget into append-only TrialLedger (`Section 4.4`)
    tl_path = Path(trial_ledger_path) if trial_ledger_path else (out_root / "trial_ledger.jsonl")
    ledger = TrialLedger(tl_path)
    ledger.append(
        trial_name="diagnose_gap",
        rule_family="gap_diagnosis",
        split=watermark_tag.lower(),
        T=len(all_cal_days),
        sr_native=0.0,
        extra={
            "n_features_tested": len(sorted_feat_names),
            "n_factors_tested": int((xs_audit or {}).get("n_factors_tested") or 0),
            "n_regime_rules_tested": int((cash_audit or {}).get("n_regime_rules_tested") or 0),
            "n_clauses_proposed": len(candidate_filters),
            "refit_prohibited": is_spent,
        },
    )

    return doc
