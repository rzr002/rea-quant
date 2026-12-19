"""General Entry Hypothesis Tournament: sparse market-state rule induction + strictly causal passive ladder anchor tournament."""

from __future__ import annotations

from typing import Any

import numpy as np

from rea_quant.ingest.market_data import lookup_market_df
from rea_quant.reverse.observability import (
    SCALE_DEPENDENT_FEATURES,
    _collect_symbol_feature_frame,
    build_cross_sectional_rank_map,
    select_dev_benchmarks,
)
from rea_quant.schema import LedgerBundle


def _induce_sparse_entry_rules(bundle: LedgerBundle, observability: dict[str, Any]) -> list[dict[str, Any]]:
    """Induce sparse 1- and 2-clause human-readable candidate rules with Laplace-smoothed lift."""
    if observability.get("verdict") in ("NO_OHLCV_DATA", "UNOBSERVABLE_DO_NOT_AUTOMATE", "INSUFFICIENT_OBSERVABLE_SAMPLES"):
        return []
    if (bundle.metadata.get("era_slice") or {}).get("underpowered_post_break_slice"):
        return []

    use_xs = bool(observability.get("cross_sectional_features_enabled"))
    xs_rank_map = build_cross_sectional_rank_map(bundle.market_ohlcv, lookback_bars=60) if use_xs else {}
    benchmarks_spec = str(bundle.metadata.get("benchmarks_spec") or "auto")
    bench_syms = select_dev_benchmarks(bundle.market_ohlcv, benchmarks_spec=benchmarks_spec, max_benchmarks=2)
    benchmark_dfs = [(bs, bundle.market_ohlcv[bs]) for bs in bench_syms if bs in bundle.market_ohlcv]

    pos_by_sym: dict[str, list[Any]] = {}
    for p in bundle.positions:
        pos_by_sym.setdefault(p.canonical_symbol, []).append(p)

    rules: list[dict[str, Any]] = []
    for d_name in ("LONG", "SHORT"):
        d_info = observability.get(d_name.lower()) or {}
        if d_info.get("status") != "OK":
            continue
        top_feats = [r["feature"] for r in (d_info.get("top_features") or [])[:5]]
        if not top_feats:
            continue

        # Pool ALL matched symbols with >= 1 entry, sort globally by ts_ms, then apply global 70% chronological cut!
        tss, xs, ys = [], [], []
        for sym, sym_pos in pos_by_sym.items():
            d_pos = [p for p in sym_pos if p.direction == d_name]
            if not d_pos:
                continue
            feats = _collect_symbol_feature_frame(
                bundle, sym, sym_pos[0].raw_symbol, xs_rank_map if use_xs else {}, benchmark_dfs
            )
            if feats is None or len(feats) < 30:
                continue
            ts = feats["ts_ms"].to_numpy(dtype=np.int64)
            warmup = min(45, max(5, len(ts) // 6))
            y = np.zeros(len(ts), dtype=int)
            for p in d_pos:
                idx = int(np.searchsorted(ts, p.open_ts_ms, side="right")) - 1
                if warmup <= idx < len(ts):
                    y[idx] = 1
            if y[warmup:].sum() >= 1:
                x_sub = np.column_stack(
                    [
                        feats[fcol].iloc[warmup:].to_numpy(dtype=float)
                        if fcol in feats.columns
                        else np.full(len(ts) - warmup, np.nan, dtype=float)
                        for fcol in top_feats
                    ]
                )
                tss.append(ts[warmup:])
                xs.append(x_sub)
                ys.append(y[warmup:])
        if not xs:
            continue

        ts_all = np.concatenate(tss)
        X_all = np.vstack(xs)
        y_all = np.concatenate(ys)
        order = np.argsort(ts_all, kind="mergesort")
        ts_all, X_all, y_all = ts_all[order], X_all[order], y_all[order]

        # Global 70% chronological dev cut
        cut_ts = int(np.quantile(np.unique(ts_all), 0.70))
        dev_mask = ts_all <= cut_ts
        X = X_all[dev_mask]
        y = y_all[dev_mask]
        n_pos = int(y.sum())
        base_rate = n_pos / max(1, len(y))
        if n_pos < 5 or len(y) < 50:
            continue

        # Search 1-clause quantile rules with Laplace smoothing alpha0=5
        candidates: list[dict[str, Any]] = []
        best_clause_masks: list[tuple[str, np.ndarray, float]] = []
        alpha0 = 5.0
        for j, fname in enumerate(top_feats):
            col = X[:, j]
            valid = np.isfinite(col)
            if valid.sum() < 50:
                continue
            qs = np.percentile(col[valid], [10, 20, 30, 70, 80, 90])
            best_for_feat = None
            for qv in qs:
                for op, mask in ((">=", col >= qv), ("<=", col <= qv)):
                    pred = mask & valid
                    n_pred = int(pred.sum())
                    if n_pred < max(10, n_pos):
                        continue
                    tp = int((pred & (y == 1)).sum())
                    recall = tp / n_pos
                    if recall < 0.20:
                        continue
                    smooth_prec = (tp + alpha0 * base_rate) / (n_pred + alpha0)
                    lift = smooth_prec / max(base_rate, 1e-9)
                    scale_mult = 0.85 if fname in SCALE_DEPENDENT_FEATURES else 1.0
                    score = float(np.log(max(lift, 1.0)) * np.sqrt(recall) * scale_mult)
                    if lift >= 2.0:
                        rec = {
                            "direction": d_name,
                            "rule": f"{fname} {op} {qv:.5g}",
                            "filter_clauses": [
                                {"feature": fname, "op": op, "threshold": round(float(qv), 6), "direction": d_name}
                            ],
                            "clauses": 1,
                            "dev_tp": tp,
                            "dev_pos_total": n_pos,
                            "dev_recall": round(recall, 4),
                            "dev_lift": round(lift, 3),
                            "score": round(score, 4),
                        }
                        candidates.append(rec)
                        if best_for_feat is None or score > best_for_feat[2]:
                            best_for_feat = (rec["rule"], pred, score)
            if best_for_feat is not None:
                best_clause_masks.append(best_for_feat)

        # Lightweight 2-clause conjunction search among top-3 distinct single clauses when n_pos >= 15
        if n_pos >= 15 and len(best_clause_masks) >= 2:
            best_clause_masks.sort(key=lambda t: t[2], reverse=True)
            top3_m = best_clause_masks[:3]
            best_1_score = top3_m[0][2]
            for a_i in range(len(top3_m)):
                for b_i in range(a_i + 1, len(top3_m)):
                    r_a, m_a, _ = top3_m[a_i]
                    r_b, m_b, _ = top3_m[b_i]
                    pred = m_a & m_b
                    n_pred = int(pred.sum())
                    if n_pred < max(10, n_pos // 2):
                        continue
                    tp = int((pred & (y == 1)).sum())
                    recall = tp / n_pos
                    if recall < 0.15:
                        continue
                    smooth_prec = (tp + alpha0 * base_rate) / (n_pred + alpha0)
                    lift = smooth_prec / max(base_rate, 1e-9)
                    score = float(np.log(max(lift, 1.0)) * np.sqrt(recall))
                    if lift >= 2.5 and score >= best_1_score * 1.10:
                        candidates.append(
                            {
                                "direction": d_name,
                                "rule": f"({r_a}) AND ({r_b})",
                                "clauses": 2,
                                "dev_tp": tp,
                                "dev_pos_total": n_pos,
                                "dev_recall": round(recall, 4),
                                "dev_lift": round(lift, 3),
                                "score": round(score, 4),
                            }
                        )

        candidates.sort(key=lambda r: r["score"], reverse=True)
        seen_f: set[str] = set()
        kept_dir = 0
        for c in candidates:
            f0 = c["rule"] if c["clauses"] == 2 else c["rule"].split()[0]
            if f0 not in seen_f:
                seen_f.add(f0)
                rules.append(c)
                kept_dir += 1
            if kept_dir >= 3:
                break
    return rules


def _run_passive_ladder_anchor_tournament(bundle: LedgerBundle) -> dict[str, Any]:
    """Strictly causal chronological 70/30 train/holdout comparison of passive resting-order price anchors.

    ANTI-LOOKAHEAD INVARIANT: Uses strictly completed bars `<= idx - 1` prior to `place_ms`
    (never `closes[idx]` or `highs[idx]`, which leak up to +bar_sec of future price action!).
    """
    batch_rows: list[dict[str, Any]] = []
    for p in bundle.positions:
        l_fills = [
            f
            for f in p.entry_fills
            if (f.order_type == "LIMIT" or f.liquidity_role == "MAKER")
            and f.order_time_ms is not None
            and f.price > 0
        ]
        if not l_fills:
            continue
        df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
        if df is None or df.empty:
            continue
        ts = df["ts_ms"].to_numpy(dtype=np.int64)
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)

        l_fills.sort(key=lambda x: (x.order_time_ms or x.timestamp_ms, x.seq_tiebreaker))
        place_ms = l_fills[0].order_time_ms or l_fills[0].timestamp_ms
        fill_lag_sec = max(0.0, (l_fills[0].timestamp_ms - place_ms) / 1000.0)
        idx = int(np.searchsorted(ts, place_ms, side="right")) - 1
        # Strictly require idx >= 61 so completed bar `idx - 1` and 60-bar lookback `[idx-60 : idx]` have ZERO lookahead!
        if idx < 61:
            continue
        ref_px = float(closes[idx - 1])
        if ref_px <= 0:
            continue
        near_px = min(f.price for f in l_fills) if p.direction == "SHORT" else max(f.price for f in l_fills)
        offset_pct = (
            (near_px / ref_px - 1.0) * 100.0
            if p.direction == "SHORT"
            else (1.0 - near_px / ref_px) * 100.0
        )
        if offset_pct < 0 or offset_pct > 150:
            continue

        # Strictly completed bars `[idx - 60 : idx]` (excludes active bar `idx`!)
        c_win = closes[idx - 60 : idx]
        h_win = highs[idx - 60 : idx]
        l_win = lows[idx - 60 : idx]
        lr = np.diff(np.log(np.maximum(c_win, 1e-12)))
        rv60 = float(np.sqrt(np.sum(lr**2)) * 100.0)
        atr60 = float(np.mean((h_win - l_win) / np.maximum(c_win, 1e-12)) * 100.0)
        sw60 = (
            (float(h_win.max()) / ref_px - 1.0) * 100.0
            if p.direction == "SHORT"
            else (1.0 - float(l_win.min()) / ref_px) * 100.0
        )
        sw240 = None
        if idx >= 240:
            h240 = highs[idx - 240 : idx]
            l240 = lows[idx - 240 : idx]
            sw240 = (
                (float(h240.max()) / ref_px - 1.0) * 100.0
                if p.direction == "SHORT"
                else (1.0 - float(l240.min()) / ref_px) * 100.0
            )
        batch_rows.append(
            {
                "place_ms": place_ms,
                "fill_lag_sec": fill_lag_sec,
                "symbol": p.canonical_symbol,
                "direction": p.direction,
                "offset_pct": offset_pct,
                "rv60": rv60,
                "atr60": atr60,
                "sw60": max(0.0, sw60),
                "sw240": max(0.0, sw240) if sw240 is not None else None,
            }
        )

    if len(batch_rows) < 6:
        return {"applicable": False, "batches": len(batch_rows)}

    batch_rows.sort(key=lambda r: r["place_ms"])
    cut = max(3, int(len(batch_rows) * 0.70))
    train = batch_rows[:cut]
    test = batch_rows[cut:]
    if not test:
        return {"applicable": False, "batches": len(batch_rows)}

    models: list[dict[str, Any]] = []

    def _eval_model(name: str, pred_fn, coef: float) -> None:
        errs = [abs(r["offset_pct"] - pred_fn(r)) for r in test if pred_fn(r) is not None]
        if not errs:
            return
        models.append(
            {
                "model": name,
                "fitted_coef": round(coef, 4),
                "train_n": len(train),
                "test_n": len(errs),
                "holdout_median_abs_err_pp": round(float(np.median(errs)), 3),
                "holdout_mean_abs_err_pp": round(float(np.mean(errs)), 3),
                "within_1pp_hits": sum(1 for e in errs if e <= 1.0),
            }
        )

    c_fixed = float(np.median([r["offset_pct"] for r in train]))
    _eval_model("fixed_pct", lambda r: c_fixed, c_fixed)

    rv_ratios = [r["offset_pct"] / max(r["rv60"], 0.05) for r in train]
    c_rv = float(np.median(rv_ratios))
    _eval_model("rv_60m_scaled", lambda r: c_rv * r["rv60"], c_rv)

    atr_ratios = [r["offset_pct"] / max(r["atr60"], 0.02) for r in train]
    c_atr = float(np.median(atr_ratios))
    _eval_model("atr_60m_scaled", lambda r: c_atr * r["atr60"], c_atr)

    c_sw60 = float(np.median([r["offset_pct"] - r["sw60"] for r in train]))
    _eval_model("swing_60m_plus_pct", lambda r: r["sw60"] + c_sw60, c_sw60)

    tr240 = [r for r in train if r["sw240"] is not None]
    if len(tr240) >= 3:
        c_sw240 = float(np.median([r["offset_pct"] - float(r["sw240"]) for r in tr240]))
        _eval_model(
            "swing_240m_plus_pct",
            lambda r: (float(r["sw240"]) + c_sw240) if r["sw240"] is not None else None,
            c_sw240,
        )

    models.sort(key=lambda m: m["holdout_mean_abs_err_pp"])
    resting_60s = [r["offset_pct"] for r in batch_rows if r["fill_lag_sec"] >= 60.0]
    return {
        "applicable": True,
        "total_batches": len(batch_rows),
        "median_near_offset_pct": round(float(np.median([r["offset_pct"] for r in batch_rows])), 3),
        "resting_60s_batches": len(resting_60s),
        "resting_60s_median_near_offset_pct": round(float(np.median(resting_60s)), 3) if resting_60s else None,
        "best_anchor_model": models[0]["model"] if models else None,
        "models": models,
    }


def run_entry_reverse(
    bundle: LedgerBundle,
    observability: dict[str, Any],
    botness: dict[str, Any],
) -> dict[str, Any]:
    """Run general entry signal reverse-engineering gated by Bot-ness, Era Power, and Observability."""
    direction_sleeves = observability.get("direction_sleeves") or {}
    if botness["verdict"] == "DISCRETIONARY_NO_BOT_FINGERPRINT":
        return {
            "status": "SKIPPED_DISCRETIONARY_GATE",
            "sparse_candidate_rules": [],
            "passive_anchor_tournament": {"applicable": False},
            "direction_sleeves": direction_sleeves,
        }
    if (bundle.metadata.get("era_slice") or {}).get("underpowered_post_break_slice"):
        return {
            "status": "SKIPPED_UNDERPOWERED_ERA_SLICE",
            "sparse_candidate_rules": [],
            "passive_anchor_tournament": {"applicable": False},
            "direction_sleeves": direction_sleeves,
        }

    sparse_rules = _induce_sparse_entry_rules(bundle, observability)
    anchor_tourn = _run_passive_ladder_anchor_tournament(bundle)
    return {
        "status": "COMPLETED",
        "sparse_candidate_rules": sparse_rules,
        "passive_anchor_tournament": anchor_tourn,
        "direction_sleeves": direction_sleeves,
    }
