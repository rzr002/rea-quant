"""4-Way Edge Decomposition (Entry x Exit counterfactual x Sizing x Beta/Carry) & Kill-Switches."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from rea_quant.forensics.execution import extract_windowed_daily_twr
from rea_quant.ingest.market_data import infer_bar_interval_sec, lookup_market_df
from rea_quant.schema import LedgerBundle


def _simulate_exitlab_stop_first(
    df: pd.DataFrame,
    open_ts_ms: int,
    entry_px: float,
    signed_dir: int,
    sl_pct: float | None = None,
    tp_pct: float | None = None,
    trail_pct: float | None = None,
    breakeven_arm_pct: float | None = None,
    max_hold_bars: int | None = None,
    slip_bps: float = 5.0,
) -> float | None:
    """Deterministic stop-first intrabar counterfactual exit replay (no lookahead)."""
    if df is None or df.empty or entry_px <= 0:
        return None
    sub = df[df["ts_ms"] > open_ts_ms]
    if sub.empty:
        return None

    slip = slip_bps / 10000.0
    stop_px = entry_px * (1.0 - signed_dir * sl_pct) if sl_pct is not None else None
    tp_px = entry_px * (1.0 + signed_dir * tp_pct) if tp_pct is not None else None
    peak_px = entry_px
    be_armed = False

    opens = sub["open"].to_numpy()
    highs = sub["high"].to_numpy()
    lows = sub["low"].to_numpy()
    closes = sub["close"].to_numpy()
    n_bars = len(sub)
    limit = min(n_bars, max_hold_bars) if max_hold_bars is not None else n_bars

    for m in range(limit):
        o, h, l, c = float(opens[m]), float(highs[m]), float(lows[m]), float(closes[m])
        # 1. Open gap check
        if stop_px is not None:
            if (signed_dir == 1 and o <= stop_px) or (signed_dir == -1 and o >= stop_px):
                exit_px = o * (1.0 - signed_dir * slip)
                return signed_dir * (exit_px / entry_px - 1.0)
        if tp_px is not None:
            if (signed_dir == 1 and o >= tp_px) or (signed_dir == -1 and o <= tp_px):
                return signed_dir * (o / entry_px - 1.0)

        # 2. Priority 1: Stop-first inside bar (conservative when both SL & TP lie in [l, h])
        if stop_px is not None:
            if (signed_dir == 1 and l <= stop_px) or (signed_dir == -1 and h >= stop_px):
                exit_px = stop_px * (1.0 - signed_dir * slip)
                return signed_dir * (exit_px / entry_px - 1.0)

        # 3. Priority 2: Target
        if tp_px is not None:
            if (signed_dir == 1 and h >= tp_px) or (signed_dir == -1 and l <= tp_px):
                return signed_dir * (tp_px / entry_px - 1.0)

        # 4. End-of-bar anti-lookahead state update (effective strictly for bar m+1)
        if signed_dir == 1:
            peak_px = max(peak_px, h)
        else:
            peak_px = min(peak_px, l)

        if breakeven_arm_pct is not None and not be_armed:
            fav = signed_dir * (peak_px / entry_px - 1.0)
            if fav >= breakeven_arm_pct:
                be_armed = True
                be_px = entry_px * (1.0 + signed_dir * 0.001)
                stop_px = (
                    max(stop_px, be_px)
                    if (stop_px is not None and signed_dir == 1)
                    else (min(stop_px, be_px) if (stop_px is not None and signed_dir == -1) else be_px)
                )

        if trail_pct is not None:
            cand_stop = peak_px * (1.0 - signed_dir * trail_pct)
            if stop_px is None:
                stop_px = cand_stop
            elif signed_dir == 1:
                stop_px = max(stop_px, cand_stop)
            else:
                stop_px = min(stop_px, cand_stop)

    # Time exit on final bar close
    exit_px = float(closes[limit - 1]) * (1.0 - signed_dir * slip)
    return signed_dir * (exit_px / entry_px - 1.0)


def _prediction_calibration_and_clustering(closed: list[Any]) -> dict[str, Any] | None:
    """Compute calibration/Brier score, share-weighted edge & event-clustered t-stat for binary markets."""
    pred_pos = [
        p
        for p in closed
        if p.asset_class == "prediction" and 0.0 < p.avg_entry_price < 1.0 and p.avg_exit_price is not None
    ]
    if len(pred_pos) < 5:
        return None
    ps = np.array([p.avg_entry_price for p in pred_pos], dtype=float)
    ys = np.array([1.0 if (p.avg_exit_price or 0.0) >= 0.5 else 0.0 for p in pred_pos], dtype=float)
    ws = np.array([max(p.total_entry_qty, 1e-9) for p in pred_pos], dtype=float)
    spends = np.array([max(p.peak_notional_usd, 1e-9) for p in pred_pos], dtype=float)

    unwtd_px = float(np.mean(ps))
    unwtd_wr = float(np.mean(ys))
    unwtd_edge_pp = (unwtd_wr - unwtd_px) * 100.0
    wtd_px = float(np.sum(ws * ps) / np.sum(ws))
    wtd_wr = float(np.sum(ws * ys) / np.sum(ws))
    wtd_edge_pp = (wtd_wr - wtd_px) * 100.0
    brier = float(np.mean((ys - ps) ** 2))

    # Event-clustered t-stat across independent `market_group_id` clusters
    by_evt: dict[str, float] = defaultdict(float)
    for p in pred_pos:
        ekey = p.market_group_id or p.canonical_symbol
        by_evt[ekey] += p.net_pnl_quote
    evt_pnls = np.array(list(by_evt.values()), dtype=float)
    evt_t = None
    evt_p = None
    if len(evt_pnls) >= 5 and float(np.std(evt_pnls, ddof=1)) > 1e-9:
        evt_t = float(np.mean(evt_pnls) / (np.std(evt_pnls, ddof=1) / math.sqrt(len(evt_pnls))))
        evt_p = float(1.0 - stats.t.cdf(evt_t, df=len(evt_pnls) - 1))

    rho_spend_px = float(stats.spearmanr(spends, ps)[0]) if np.std(spends) > 1e-9 and np.std(ps) > 1e-9 else 0.0
    rho_spend_edge = float(stats.spearmanr(spends, ys - ps)[0]) if np.std(spends) > 1e-9 else 0.0

    return {
        "n_markets": len(pred_pos),
        "n_unique_events": len(by_evt),
        "unweighted_implied_prob": round(unwtd_px, 4),
        "unweighted_win_rate": round(unwtd_wr, 4),
        "unweighted_edge_pp": round(unwtd_edge_pp, 3),
        "share_weighted_implied_prob": round(wtd_px, 4),
        "share_weighted_win_rate": round(wtd_wr, 4),
        "share_weighted_edge_pp": round(wtd_edge_pp, 3),
        "sizing_edge_lift_pp": round(wtd_edge_pp - unwtd_edge_pp, 3),
        "brier_score": round(brier, 4),
        "spearman_spend_vs_price": round(rho_spend_px, 4),
        "spearman_spend_vs_outcome_edge": round(rho_spend_edge, 4),
        "event_clustered_t_stat": round(evt_t, 3) if evt_t is not None else None,
        "event_clustered_one_sided_p": round(evt_p, 4) if evt_p is not None else None,
    }


def run_edge_decomposition_and_kill_switches(
    bundle: LedgerBundle,
    forensics: dict[str, Any],
    markout: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Run 4-Way Edge Decomposition (Entry x Exit x Sizing x Beta/Carry) and Kill-Switch diagnostics."""
    rng = np.random.default_rng(seed)
    closed = [
        p
        for p in bundle.positions
        if (
            p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED")
            or (p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED") and p.close_ts_ms is not None)
        )
        and p.avg_entry_price > 0
    ]
    n = len(closed)

    # --- 1. Entry Alpha (Duration-matched neutral exit vs Circular Shift Null with dynamic per-symbol bar_sec!) ---
    actual_fixed_rets: list[float] = []
    flip_rets: list[float] = []
    shift_null_means: list[float] = []
    e_ratios: list[float] = []

    ohlcv_pairs = []
    for p in closed:
        df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
        if df is not None and not df.empty:
            ohlcv_pairs.append((p, df))

    if ohlcv_pairs:
        med_hold_sec = float(np.median([p.hold_duration_sec or 600.0 for p, _ in ohlcv_pairs]))
        mfe_list, mae_list = [], []
        sym_hold_bars_map: dict[str, int] = {}
        eval_pairs = []

        for p, df in ohlcv_pairs:
            bar_sec = infer_bar_interval_sec(df)
            # Skip ultra-coarse bars where bar resolution is much longer than trade duration
            if bar_sec > max(med_hold_sec * 1.5, 60.0) and len(ohlcv_pairs) > 5:
                continue
            sym_hold_bars = max(1, int(round(med_hold_sec / bar_sec)))
            sym_hold_bars_map[p.canonical_symbol] = sym_hold_bars
            ep = p.initial_entry_price if (p.initial_entry_price and p.initial_entry_price > 0) else p.avg_entry_price
            r_act = _simulate_exitlab_stop_first(
                df, p.open_ts_ms, ep, p.signed_dir, max_hold_bars=sym_hold_bars, slip_bps=0.0
            )
            if r_act is not None:
                actual_fixed_rets.append(r_act)
                flip_rets.append(-r_act)
                eval_pairs.append((p, df, sym_hold_bars))
            sub = df[df["ts_ms"] > p.open_ts_ms].head(sym_hold_bars)
            if not sub.empty:
                hi, lo = float(sub["high"].max()), float(sub["low"].min())
                if p.signed_dir == 1:
                    mfe_list.append(max(0.0, (hi - ep) / ep))
                    mae_list.append(max(1e-6, (ep - lo) / ep))
                else:
                    mfe_list.append(max(0.0, (ep - lo) / ep))
                    mae_list.append(max(1e-6, (hi - ep) / ep))
        if mfe_list and mae_list:
            e_ratios.append(float(np.mean(mfe_list) / max(np.mean(mae_list), 1e-6)))

        # Circular stale-time shift null (B=250 draws) using each symbol's own bar_sec!
        if actual_fixed_rets:
            sym_fwd: dict[str, np.ndarray] = {}
            for p, df, hb in eval_pairs:
                sym = p.canonical_symbol
                if sym in sym_fwd:
                    continue
                c = df["close"].to_numpy(dtype=float)
                if len(c) > hb + 5 and np.all(c[:-hb] > 0):
                    sym_fwd[sym] = c[hb:] / c[:-hb] - 1.0
            valid_pairs = [
                (p.canonical_symbol, p.signed_dir)
                for p, _, _ in eval_pairs
                if p.canonical_symbol in sym_fwd and len(sym_fwd[p.canonical_symbol]) > 10
            ]
            if valid_pairs:
                for _ in range(250):
                    draws = []
                    for sym, sdir in valid_pairs:
                        arr = sym_fwd[sym]
                        draws.append(sdir * float(arr[int(rng.integers(0, len(arr)))]))
                    shift_null_means.append(float(np.mean(draws)))

    entry_mean = float(np.mean(actual_fixed_rets)) if actual_fixed_rets else None
    null_mean = float(np.mean(shift_null_means)) if shift_null_means else None
    p_shift = (
        float((1 + sum(1 for x in shift_null_means if x >= (entry_mean or 0.0))) / (len(shift_null_means) + 1))
        if shift_null_means and entry_mean is not None
        else None
    )
    entry_alpha = {
        "evaluated_n": len(actual_fixed_rets),
        "actual_entry_mech_exit_mean_pct": round(entry_mean * 100.0, 4) if entry_mean is not None else None,
        "stale_shift_null_mean_pct": round(null_mean * 100.0, 4) if null_mean is not None else None,
        "entry_alpha_delta_pct": round((entry_mean - null_mean) * 100.0, 4)
        if (entry_mean is not None and null_mean is not None)
        else None,
        "stale_shift_p_value": round(p_shift, 4) if p_shift is not None else None,
        "e_ratio": round(e_ratios[0], 3) if e_ratios else None,
    }

    # --- 2. Exit Alpha (Counterfactual stop-first exit battery using dynamic bar_sec & initial_entry_price!) ---
    exit_cf_table: list[dict[str, Any]] = []
    if ohlcv_pairs and not all(p.asset_class == "prediction" for p, _ in ohlcv_pairs):
        win_maes = [
            p.mae_pct / 100.0
            for p, _ in ohlcv_pairs
            if p.net_pnl_quote > 0 and p.mae_pct is not None and p.mae_pct > 0.2
        ]
        r_unit = float(np.clip(np.percentile(win_maes, 75), 0.01, 0.06)) if win_maes else 0.02
        med_hold_sec = float(np.median([p.hold_duration_sec or 600.0 for p, _ in ohlcv_pairs]))

        configs = [
            ("fixed_1R_2R", {"sl_pct": r_unit, "tp_pct": 2.0 * r_unit, "hold_mult": 4.0}),
            ("fixed_1R_3R", {"sl_pct": r_unit, "tp_pct": 3.0 * r_unit, "hold_mult": 4.0}),
            ("trailing_2pct", {"sl_pct": 1.5 * r_unit, "trail_pct": max(0.01, r_unit), "hold_mult": 4.0}),
            (
                "breakeven_plus_2R",
                {"sl_pct": r_unit, "tp_pct": 2.0 * r_unit, "breakeven_arm_pct": r_unit, "hold_mult": 4.0},
            ),
            ("fixed_median_hold", {"hold_mult": 1.0}),
        ]
        for cname, cfg in configs:
            diffs = []
            cf_rets = []
            act_rets = []
            hold_mult = float(cfg["hold_mult"])
            sim_kwargs = {k: v for k, v in cfg.items() if k != "hold_mult"}
            for p, df in ohlcv_pairs:
                bar_sec = infer_bar_interval_sec(df)
                hb = max(1, int(round((med_hold_sec * hold_mult) / bar_sec)))
                ep = p.initial_entry_price if (p.initial_entry_price and p.initial_entry_price > 0) else p.avg_entry_price
                cf_r = _simulate_exitlab_stop_first(df, p.open_ts_ms, ep, p.signed_dir, max_hold_bars=hb, **sim_kwargs)
                if cf_r is not None:
                    act_rets.append(p.return_pct_unlev)
                    cf_rets.append(cf_r)
                    diffs.append(p.return_pct_unlev - cf_r)
            if len(diffs) >= 5:
                try:
                    _, p_val = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
                except ValueError:
                    p_val = 1.0
                exit_cf_table.append(
                    {
                        "benchmark": cname,
                        "n": len(diffs),
                        "actual_mean_pct": round(float(np.mean(act_rets)) * 100.0, 4),
                        "cf_mean_pct": round(float(np.mean(cf_rets)) * 100.0, 4),
                        "exit_alpha_vs_cf_pct": round(float(np.mean(diffs)) * 100.0, 4),
                        "wilcoxon_p": round(float(p_val), 4),
                        "mechanical_beats_actual": bool(float(np.mean(cf_rets)) > float(np.mean(act_rets))),
                    }
                )

    # --- 3. Sizing Alpha (Exact Cov(w, r) & Spearman rank test + Prediction Calibration) ---
    sizing_alpha: dict[str, Any] = {"evaluated_n": 0}
    if n >= 6:
        weights = np.array([p.peak_notional_usd / max(p.equity_at_open or 20000.0, 1.0) for p in closed], dtype=float)
        rets = np.array([p.return_pct_unlev for p in closed], dtype=float)
        if np.std(weights) > 1e-9 and np.std(rets) > 1e-9:
            rho, rho_p = stats.spearmanr(weights, rets)
            actual_w_ret = float(np.sum(weights * rets))
            const_w_ret = float(np.sum(np.full_like(weights, np.mean(weights)) * rets))
            perm_vals = [float(np.sum(rng.permutation(weights) * rets)) for _ in range(500)]
            p_size = float((1 + sum(1 for x in perm_vals if x >= actual_w_ret)) / 501)
            sizing_alpha = {
                "evaluated_n": n,
                "spearman_size_return_rho": round(float(rho), 4),
                "spearman_p_value": round(float(rho_p), 4),
                "actual_weighted_return_sum": round(actual_w_ret, 4),
                "equal_notional_return_sum": round(const_w_ret, 4),
                "sizing_cov_delta": round(actual_w_ret - const_w_ret, 4),
                "size_permutation_p_value": round(p_size, 4),
            }

    pred_calib = _prediction_calibration_and_clustering(closed)
    if pred_calib is not None:
        sizing_alpha["prediction_calibration"] = pred_calib

    # --- 4. Beta & Carry Attribution (BTCUSDT + Equal-Weight Traded-Universe Index, NO random-altcoin fallback!) ---
    carry_share = forensics["headline"]["carry_pnl_share"]
    beta_attr: dict[str, Any] = {"carry_pnl_share": carry_share, "benchmark_symbol": None, "market_beta": None, "alpha_ann_pct": None}
    if bundle.market_ohlcv and len(bundle.equity_curve) >= 5:
        _, strat_d, _, _, _ = extract_windowed_daily_twr(bundle)
        if not strat_d.empty:
            # Never silently regress against a random altcoin — require explicit BTCUSDT or ETHUSDT benchmark!
            bench_sym = (
                "BTCUSDT"
                if "BTCUSDT" in bundle.market_ohlcv
                else ("ETHUSDT" if "ETHUSDT" in bundle.market_ohlcv else None)
            )
            if bench_sym is not None:
                bdf = bundle.market_ohlcv[bench_sym]
                b_day = pd.to_datetime(bdf["ts_ms"], unit="ms", utc=True).dt.floor("D")
                bench_d = pd.Series(bdf["close"].to_numpy(dtype=float), index=b_day).groupby(level=0).last().pct_change().dropna()
                joined = pd.concat([strat_d.rename("s"), bench_d.rename("b")], axis=1, sort=True).dropna()
                if len(joined) >= 4 and joined["b"].std(ddof=1) > 1e-10:
                    slope, intercept, r_val, _, _ = stats.linregress(joined["b"], joined["s"])
                    beta_attr.update(
                        {
                            "benchmark_symbol": bench_sym,
                            "overlap_days": len(joined),
                            "market_beta": round(float(slope), 4),
                            "r_squared": round(float(r_val**2), 4),
                            "alpha_daily_pct": round(float(intercept) * 100.0, 4),
                            "alpha_ann_pct": round(float(intercept) * 365.0 * 100.0, 2),
                        }
                    )

            # Equal-Weight Traded-Universe Index when >= 5 symbols have OHLCV
            if len(bundle.market_ohlcv) >= 5 and not strat_d.empty:
                ew_cols = []
                for sym, sdf in bundle.market_ohlcv.items():
                    if len(sdf) < 10 or sdf.attrs.get("series_type") == "probability_curve":
                        continue
                    s_day = pd.to_datetime(sdf["ts_ms"], unit="ms", utc=True).dt.floor("D")
                    sr = pd.Series(sdf["close"].to_numpy(dtype=float), index=s_day).groupby(level=0).last().pct_change()
                    if sr.notna().sum() >= 4:
                        ew_cols.append(sr.rename(sym))
                if len(ew_cols) >= 5:
                    ew_df = pd.concat(ew_cols, axis=1, sort=True)
                    ew_ret = ew_df.mean(axis=1).dropna()
                    j_ew = pd.concat([strat_d.rename("s"), ew_ret.rename("u")], axis=1, sort=True).dropna()
                    if len(j_ew) >= 4 and j_ew["u"].std(ddof=1) > 1e-10:
                        sl_u, int_u, r_u, _, _ = stats.linregress(j_ew["u"], j_ew["s"])
                        beta_attr["universe_ew_symbols"] = len(ew_cols)
                        beta_attr["universe_ew_beta"] = round(float(sl_u), 4)
                        beta_attr["universe_ew_r_squared"] = round(float(r_u**2), 4)
                        beta_attr["universe_ew_alpha_ann_pct"] = round(float(int_u) * 365.0 * 100.0, 2)

            # Optional platform mark-to-market daily ROI chart attribution (when Binance charts.json is present)
            pcharts = bundle.metadata.get("platform_charts") or {}
            roi_series = pcharts.get("ROI_90D") or pcharts.get("ROI_180D") or pcharts.get("ROI_30D")
            if isinstance(roi_series, list) and len(roi_series) >= 10:
                p_pts = []
                for pt in roi_series:
                    t = pt.get("dateTime")
                    v = pt.get("value")
                    if t is not None and v is not None:
                        p_pts.append((int(t), 1.0 + float(v) / 100.0))
                if len(p_pts) >= 10:
                    pdf = pd.DataFrame(p_pts, columns=["ts_ms", "nav"]).sort_values("ts_ms")
                    pdf["day"] = pd.to_datetime(pdf["ts_ms"], unit="ms", utc=True).dt.floor("D")
                    p_ret = pdf.groupby("day")["nav"].last().pct_change().dropna()
                    if len(p_ret) >= 5 and p_ret.std(ddof=1) > 1e-12:
                        beta_attr["platform_mtm_days"] = len(p_ret)
                        beta_attr["platform_mtm_sharpe_ann"] = round(float(p_ret.mean() / p_ret.std(ddof=1) * math.sqrt(365.0)), 3)
                        if bench_sym is not None:
                            bdf = bundle.market_ohlcv[bench_sym]
                            b_day = pd.to_datetime(bdf["ts_ms"], unit="ms", utc=True).dt.floor("D")
                            bench_d = pd.Series(bdf["close"].to_numpy(dtype=float), index=b_day).groupby(level=0).last().pct_change().dropna()
                            jp = pd.concat([p_ret.rename("s"), bench_d.rename("b")], axis=1, sort=True).dropna()
                            if len(jp) >= 5 and jp["b"].std(ddof=1) > 1e-10:
                                sl_p, _, r_p, _, _ = stats.linregress(jp["b"], jp["s"])
                                beta_attr["platform_mtm_btc_beta"] = round(float(sl_p), 4)
                                beta_attr["platform_mtm_btc_r2"] = round(float(r_p**2), 4)

    # --- 5. Kill-Switch Red-Flag Diagnostics ---
    kill_switches: list[dict[str, Any]] = []
    hl = forensics["headline"]

    # KS-1: Copy-Decay / Latency Sensitive
    half_life = markout.get("alpha_half_life_sec")
    if half_life is not None and half_life <= 60.0 and (hl["median_hold_sec"] or 9999) < 300:
        kill_switches.append(
            {
                "code": "LATENCY_SENSITIVE_UNCOPYABLE",
                "severity": "HIGH",
                "evidence": f"Alpha half-life <= {half_life:.0f}s with median hold {hl['median_hold_sec']}s.",
            }
        )

    # KS-2: Martingale / No-Stop Tail Risk
    win_maes_all = [p.mae_pct for p in closed if p.net_pnl_quote > 0 and p.mae_pct is not None]
    win_rets_all = [p.return_pct_unlev * 100.0 for p in closed if p.net_pnl_quote > 0]
    wmr = (
        (float(np.median(win_maes_all)) / max(float(np.median(win_rets_all)), 0.1))
        if (win_maes_all and win_rets_all)
        else 0.0
    )
    htr = (
        (hl["loss_median_hold_sec"] / max(hl["win_median_hold_sec"], 1.0))
        if (hl["loss_median_hold_sec"] and hl["win_median_hold_sec"])
        else 1.0
    )
    underwater_n = forensics["mae_mfe"]["underwater_winners_20pct_count"]
    is_pred = bool(closed) and all(p.asset_class == "prediction" for p in closed)
    if (not is_pred) and (
        (hl["win_rate"] >= 0.80 and (underwater_n >= 2 or wmr > 2.0))
        or (htr > 3.5 and (hl["max_drawdown_pct"] or 0) < -15.0)
    ):
        kill_switches.append(
            {
                "code": "TAIL_RISK_OR_LOOSE_STOP",
                "severity": "HIGH",
                "evidence": f"Win rate {hl['win_rate']:.1%}, underwater winners (>20% MAE): {underwater_n}, WMR={wmr:.2f}, HTR={htr:.2f}. Requires Hardened risk caps.",
            }
        )

    # KS-3: Off-Venue Hedge / Pure Carry Leg
    if carry_share >= 0.55 and (entry_alpha.get("entry_alpha_delta_pct") or 0.0) <= 0.05:
        kill_switches.append(
            {
                "code": "CARRY_OR_OFF_VENUE_HEDGE_SUSPECTED",
                "severity": "MEDIUM",
                "evidence": f"Funding/carry accounts for {carry_share:.1%} of net PnL; verify off-venue spot hedge before directional copying.",
            }
        )

    # KS-4: PnL Concentration Warning (Leave-Top-2-Out)
    if hl["top2_pnl_share"] is not None and hl["top2_pnl_share"] > 0.65 and hl["pnl_ex_top2_usd"] <= 0:
        kill_switches.append(
            {
                "code": "CONCENTRATION_WARNING",
                "severity": "HIGH",
                "evidence": f"Top 2 trades account for {hl['top2_pnl_share']:.1%} of net PnL; PnL ex-top-2 = ${hl['pnl_ex_top2_usd']}.",
            }
        )

    # KS-5: Small-Sample Inferential Block
    power_tier = "TIER_0_INFERENTIAL_BLOCK" if n < 30 else ("TIER_1_LOW_POWER" if n < 80 else "TIER_2_STANDARD")
    if n < 30:
        kill_switches.append(
            {
                "code": "SMALL_SAMPLE_INFERENTIAL_BLOCK",
                "severity": "MEDIUM",
                "evidence": f"Only {n} closed positions (<30); block formal ML induction and DSR certification.",
            }
        )

    # KS-6: Structural Regime Shift Advisory
    reg = forensics.get("structural_regime_shift") or {}
    if reg.get("detected"):
        kill_switches.append(
            {
                "code": "STRUCTURAL_REGIME_SHIFT",
                "severity": "MEDIUM",
                "evidence": "Major shift between early vs. late halves: " + "; ".join(reg.get("triggers") or []),
            }
        )

    # KS-7: Hidden Averaging-Down Martingale (`RFC-V052-FORENSICS-ADD-DIRECTION`)
    is_pred_book = is_pred or (bool(bundle.positions) and all(p.asset_class == "prediction" for p in bundle.positions))
    add_dir = forensics.get("add_direction_audit") or {}
    avg_down_adds = int(add_dir.get("averaging_down_adds") or 0)
    avg_down_ratio = float(add_dir.get("averaging_down_ratio") or 0.0)
    if (not is_pred_book) and avg_down_adds >= 10 and avg_down_ratio >= 0.70:
        kill_switches.append(
            {
                "code": "HIDDEN_AVERAGING_DOWN_MARTINGALE",
                "severity": "HIGH",
                "evidence": (
                    f"Averaging-down adds={avg_down_adds}/{int(add_dir.get('directional_adds') or 0)} "
                    f"({avg_down_ratio:.1%}) across {int(add_dir.get('positions_with_adds') or 0)} scaled positions "
                    "(logical entry adds executed into adverse price excursions)."
                ),
            }
        )

    return {
        "power_tier": power_tier,
        "entry_alpha": entry_alpha,
        "exit_counterfactuals": exit_cf_table,
        "sizing_alpha": sizing_alpha,
        "beta_and_carry": beta_attr,
        "kill_switches": kill_switches,
    }
