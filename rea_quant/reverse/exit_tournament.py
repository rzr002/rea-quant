"""Purged train/holdout Exit-Trigger Tournament (H1-H7), Stop-Loss Basis & Faithful vs. Hardened Dual Specs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import infer_bar_interval_sec, lookup_market_df
from rea_quant.schema import CanonicalPosition, LedgerBundle


def _precompute_symbol_indicators(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return `(ts, highs, lows, closes, ema20_causal, atr14_causal, bar_sec)` with strict 1-bar shift."""
    ts = df["ts_ms"].to_numpy(dtype=np.int64)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    c_ser = pd.Series(closes)
    h_ser = pd.Series(highs)
    l_ser = pd.Series(lows)
    ema20 = c_ser.ewm(span=20, adjust=False).mean().shift(1).bfill().to_numpy(dtype=float)
    tr = np.maximum(h_ser - l_ser, np.maximum((h_ser - c_ser.shift(1)).abs(), (l_ser - c_ser.shift(1)).abs()))
    atr14 = tr.rolling(14, min_periods=3).mean().shift(1).bfill().to_numpy(dtype=float)
    bar_sec = infer_bar_interval_sec(df)
    return ts, highs, lows, closes, ema20, atr14, bar_sec


def _eval_exit_rule_on_positions(
    positions: list[CanonicalPosition],
    ind_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
    rule_kind: str,
    param: tuple[float, ...],
) -> dict[str, Any]:
    """Replay a candidate exit trigger on actual entry paths and score timing + return fidelity."""
    time_errs: list[float] = []
    ret_errs_pp: list[float] = []
    joint_hits = 0
    triggered = 0
    evaluated = 0
    bar_secs_seen: list[float] = []

    for p in positions:
        if p.close_ts_ms is None or p.avg_entry_price <= 0:
            continue
        ind = ind_cache.get(p.canonical_symbol)
        if ind is None:
            continue
        ts_all, highs_all, lows_all, closes_all, ema20_all, atr14_all, bar_sec = ind
        bar_ms = int(round(bar_sec * 1000.0))
        bar_secs_seen.append(bar_sec)

        # Include entry bar containing open_ts_ms so sub-minute / single-bar holds aren't skipped
        i0 = int(np.searchsorted(ts_all, p.open_ts_ms - bar_ms + 1, side="left"))
        i1 = int(np.searchsorted(ts_all, p.close_ts_ms + max(300_000, 3 * bar_ms), side="right"))
        if i1 - i0 < 1:
            continue

        ts = ts_all[i0:i1]
        highs = highs_all[i0:i1]
        lows = lows_all[i0:i1]
        closes = closes_all[i0:i1]
        ema20 = ema20_all[i0:i1]
        atr14 = atr14_all[i0:i1]

        evaluated += 1
        ep = p.initial_entry_price if (p.initial_entry_price and p.initial_entry_price > 0) else p.avg_entry_price
        s = p.signed_dir
        obs_ret_pp = p.return_pct_unlev * 100.0
        time_tol_sec = max(60.0, 1.5 * bar_sec)

        trig_ts: int | None = None
        trig_ret_pp: float | None = None
        peak_fav = 0.0
        peak_px = ep
        armed = False
        atr0 = float(atr14[0]) if (np.isfinite(atr14[0]) and atr14[0] > 0) else ep * 0.015
        atr_stop_px = (ep - s * param[0] * atr0) if rule_kind == "H6_atr_trail" else None

        for k in range(len(ts)):
            hi_k = float(highs[k])
            lo_k = float(lows[k])
            cl_k = float(closes[k])
            fav_px = hi_k if s == 1 else lo_k
            adv_px = lo_k if s == 1 else hi_k
            fav_hi = s * (fav_px / ep - 1.0) * 100.0
            adv_lo = s * (adv_px / ep - 1.0) * 100.0  # negative when adverse
            cur_ret = s * (cl_k / ep - 1.0) * 100.0
            age_min = max(0.0, (int(ts[k]) + bar_ms - p.open_ts_ms) / 60_000.0)

            if rule_kind == "H1_fixed_tp":
                tp_pp = param[0]
                if fav_hi >= tp_pp:
                    trig_ts = int(ts[k])
                    trig_ret_pp = tp_pp
                    break

            elif rule_kind == "H2_arm_trail":
                arm_pp, trail_pp = param[0], param[1]
                if armed:
                    retrace = peak_fav - cur_ret
                    if retrace >= trail_pp:
                        trig_ts = int(ts[k])
                        trig_ret_pp = cur_ret
                        break
                peak_fav = max(peak_fav, fav_hi)
                if peak_fav >= arm_pp:
                    armed = True

            elif rule_kind == "H3_mean_reversion_ema20":
                # Real causal EMA20 reversion: exit when price reverts back to/past causal EMA20 (±buffer%)
                buf_pct = param[0] / 100.0
                e20 = float(ema20[k])
                if np.isfinite(e20) and e20 > 0 and k >= 1:
                    target_px = e20 * (1.0 + s * buf_pct)
                    if (s == 1 and hi_k >= target_px) or (s == -1 and lo_k <= target_px):
                        trig_ts = int(ts[k])
                        trig_ret_pp = s * (target_px / ep - 1.0) * 100.0
                        break

            elif rule_kind == "H4_time_decay_tp":
                early_tp, late_tp, cutoff_min = param[0], param[1], param[2]
                eff_tp = late_tp if age_min >= cutoff_min else early_tp
                if fav_hi >= eff_tp:
                    trig_ts = int(ts[k])
                    trig_ret_pp = eff_tp
                    break

            elif rule_kind == "H5_fixed_hold_time":
                hold_min = param[0]
                if age_min >= hold_min:
                    trig_ts = int(ts[k])
                    trig_ret_pp = cur_ret
                    break

            elif rule_kind == "H6_atr_trail":
                # Stop-first ATR stop-loss + Chandelier trailing stop (end-of-bar update -> zero lookahead!)
                _sl_k, arm_k, trail_k = param[0], param[1], param[2]
                if atr_stop_px is not None:
                    if (s == 1 and lo_k <= atr_stop_px) or (s == -1 and hi_k >= atr_stop_px):
                        trig_ts = int(ts[k])
                        trig_ret_pp = s * (atr_stop_px / ep - 1.0) * 100.0
                        break
                # End-of-bar causal update for bar k+1
                cur_atr = float(atr14[k]) if (np.isfinite(atr14[k]) and atr14[k] > 0) else atr0
                peak_px = max(peak_px, hi_k) if s == 1 else min(peak_px, lo_k)
                if s * (peak_px - ep) >= arm_k * cur_atr:
                    armed = True
                if armed:
                    cand = peak_px - s * trail_k * cur_atr
                    if atr_stop_px is None:
                        atr_stop_px = cand
                    else:
                        atr_stop_px = max(atr_stop_px, cand) if s == 1 else min(atr_stop_px, cand)

            elif rule_kind == "H7_sl_tp_bracket":
                sl_pp, tp_pp = param[0], param[1]
                # Stop-first priority inside bar
                if adv_lo <= -sl_pp:
                    trig_ts = int(ts[k])
                    trig_ret_pp = -sl_pp
                    break
                if fav_hi >= tp_pp:
                    trig_ts = int(ts[k])
                    trig_ret_pp = tp_pp
                    break

        if trig_ts is not None and trig_ret_pp is not None:
            triggered += 1
            t_err = abs(trig_ts - p.close_ts_ms) / 1000.0
            r_err = abs(trig_ret_pp - obs_ret_pp)
            time_errs.append(t_err)
            ret_errs_pp.append(r_err)
            if t_err <= time_tol_sec and r_err <= 1.0:
                joint_hits += 1

    med_bar_sec = float(np.median(bar_secs_seen)) if bar_secs_seen else 60.0
    miss_rate = 1.0 - (triggered / max(1, evaluated))
    p50_t = float(np.median(time_errs)) if time_errs else 99999.0
    p50_r = float(np.median(ret_errs_pp)) if ret_errs_pp else 99.0
    time_norm = max(600.0, 10.0 * med_bar_sec)
    score = 0.45 * min(1.0, p50_t / time_norm) + 0.35 * min(1.0, p50_r / 5.0) + 0.20 * miss_rate
    return {
        "evaluated": evaluated,
        "triggered": triggered,
        "joint_60s_1pp_hits": joint_hits,
        "joint_time_tol_sec": round(max(60.0, 1.5 * med_bar_sec), 1),
        "timing_err_p50_sec": round(p50_t, 2) if time_errs else None,
        "return_err_p50_pp": round(p50_r, 3) if ret_errs_pp else None,
        "score": round(score, 4),
    }


def _stop_loss_basis_audit(positions: list[CanonicalPosition]) -> dict[str, Any]:
    """Compare Price MAE vs Opening-Equity stress thresholds separating losses from winners."""
    all_losers = [p for p in positions if p.net_pnl_quote < 0]
    losers = [p for p in all_losers if p.mae_pct is not None]
    winners = [p for p in positions if p.net_pnl_quote > 0 and p.mae_pct is not None]
    if not losers:
        return {"applicable": False, "total_losses": len(all_losers), "loss_count": 0}

    best_px_thr = 15.0
    best_px_score = -99.0
    for thr in (3.0, 5.0, 8.0, 12.0, 18.0, 25.0, 35.0):
        l_hit = sum(1 for p in losers if (p.mae_pct or 0.0) >= thr)
        w_hit = sum(1 for p in winners if (p.mae_pct or 0.0) >= thr)
        sc = (l_hit / len(losers)) - 0.8 * (w_hit / max(1, len(winners)))
        if sc > best_px_score:
            best_px_score = sc
            best_px_thr = thr

    eq_losers = [p for p in losers if p.floating_loss_equity_pct is not None]
    eq_winners = [p for p in winners if p.floating_loss_equity_pct is not None]
    best_eq_thr = None
    if eq_losers:
        best_eq_score = -99.0
        for thr in (1.5, 2.5, 4.0, 6.0, 10.0, 15.0, 20.0):
            l_hit = sum(1 for p in eq_losers if abs(p.floating_loss_equity_pct or 0.0) >= thr)
            w_hit = sum(1 for p in eq_winners if abs(p.floating_loss_equity_pct or 0.0) >= thr)
            sc = (l_hit / len(eq_losers)) - 0.8 * (w_hit / max(1, len(eq_winners)))
            if sc > best_eq_score:
                best_eq_score = sc
                best_eq_thr = thr

    return {
        "applicable": True,
        "total_losses": len(all_losers),
        "loss_count": len(losers),
        "winner_count": len(winners),
        "best_price_stop_pct": best_px_thr,
        "price_stop_losers_caught": sum(1 for p in losers if (p.mae_pct or 0.0) >= best_px_thr),
        "price_stop_winners_killed": sum(1 for p in winners if (p.mae_pct or 0.0) >= best_px_thr),
        "best_equity_stop_pct": best_eq_thr,
        "max_winner_mae_pct": round(max((p.mae_pct or 0.0) for p in winners), 2) if winners else None,
        "max_loser_mae_pct": round(max((p.mae_pct or 0.0) for p in losers), 2),
    }


def _select_cta_entry_primitive(bundle: LedgerBundle) -> tuple[str, dict[str, Any]]:
    """Score causal CTA entry primitives strictly on Dev entries in `bundle` by entry-bar lift over base rate."""
    from rea_quant.reverse.kernels import CTA_LEDGER_TOURNAMENT_PRIMITIVES, compute_cta_primitive_signals

    if not bundle.positions or not bundle.market_ohlcv:
        return "donchian_breakout", {"selected": "donchian_breakout", "matched_entries": 0, "primitives": {}}

    pos_by_sym: dict[str, list[CanonicalPosition]] = {}
    for p in bundle.positions:
        if p.open_ts_ms > 0 and p.direction in ("LONG", "SHORT"):
            pos_by_sym.setdefault(p.canonical_symbol, []).append(p)

    stats_by_prim: dict[str, dict[str, int]] = {
        prim: {"hits": 0, "entries": 0, "sig_bars": 0, "total_bars": 0}
        for prim in CTA_LEDGER_TOURNAMENT_PRIMITIVES
    }
    matched_total = 0

    for sym, sym_pos in sorted(pos_by_sym.items()):
        df = lookup_market_df(bundle.market_ohlcv, sym, sym_pos[0].raw_symbol)
        if df is None or len(df) < 35:
            continue
        ordered = df.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        ts_arr = ordered["ts_ms"].to_numpy(dtype=np.int64)
        n = len(ordered)
        warmup = min(30, n // 4)
        entry_pairs: list[tuple[int, str]] = []
        for p in sym_pos:
            idx = int(np.searchsorted(ts_arr, p.open_ts_ms, side="right")) - 1
            if warmup <= idx < n:
                entry_pairs.append((idx, p.direction))
        if not entry_pairs:
            continue
        matched_total += len(entry_pairs)

        for prim in CTA_LEDGER_TOURNAMENT_PRIMITIVES:
            sig_l, sig_s, _, _ = compute_cta_primitive_signals(ordered, entry_primitive=prim)
            st = stats_by_prim[prim]
            st["entries"] += len(entry_pairs)
            st["total_bars"] += max(0, n - warmup)
            # Count direction-aligned base signal bars weighted by observed direction presence
            has_l = any(d == "LONG" for _, d in entry_pairs)
            has_s = any(d == "SHORT" for _, d in entry_pairs)
            if has_l and has_s:
                st["sig_bars"] += int((sig_l[warmup:] | sig_s[warmup:]).sum())
            elif has_l:
                st["sig_bars"] += int(sig_l[warmup:].sum())
            else:
                st["sig_bars"] += int(sig_s[warmup:].sum())

            for idx, d_str in entry_pairs:
                if (d_str == "LONG" and bool(sig_l[idx])) or (d_str == "SHORT" and bool(sig_s[idx])):
                    st["hits"] += 1

    prim_summary: dict[str, Any] = {}
    best_prim = "donchian_breakout"
    best_score = -1.0
    for prim in CTA_LEDGER_TOURNAMENT_PRIMITIVES:
        st = stats_by_prim[prim]
        ent = st["entries"]
        tot = max(1, st["total_bars"])
        hit_rate = st["hits"] / max(1, ent)
        base_rate = st["sig_bars"] / tot
        lift = ((hit_rate + 1e-4) / (base_rate + 1e-4)) if (st["hits"] >= 2 and base_rate > 0.0) else 0.0
        score = lift * math.sqrt(max(hit_rate, 1e-4)) if (ent >= 8 and lift > 1.15) else 0.0
        prim_summary[prim] = {
            "hits": st["hits"],
            "entries": ent,
            "hit_rate": round(hit_rate, 4),
            "base_rate": round(base_rate, 4),
            "lift": round(lift, 3),
            "score": round(score, 4),
        }
        if score > best_score and score > 0.0:
            best_score = score
            best_prim = prim

    return best_prim, {
        "selected": best_prim,
        "matched_entries": matched_total,
        "primitives": prim_summary,
    }


def synthesize_faithful_vs_hardened_spec(
    bundle: LedgerBundle,
    forensics: dict[str, Any],
    botness: dict[str, Any],
    entry_rev: dict[str, Any],
    exit_tourn: dict[str, Any],
) -> dict[str, Any]:
    """Emit dual strategy specs: Faithful (replicates observed behavior) vs. Hardened (production-safe risk caps)."""
    hl = forensics["headline"]
    conc = forensics["concurrency_and_exposure"]
    sz = forensics["sizing_law"]
    twap = forensics["exit_slicing"]
    em = forensics["execution_modes"]
    sl_audit = exit_tourn.get("stop_loss_audit") or {}
    imp_cost = forensics.get("implied_cost_forensics") or {}

    is_pred = bool(bundle.positions) and all(p.asset_class == "prediction" for p in bundle.positions)
    primary_arch = botness["primary_archetype"]

    obs_max_conc = max(1, conc["peak_concurrent_positions"])
    obs_max_lev = 1.0 if is_pred else (conc.get("peak_gross_leverage_est") or 3.0)
    obs_price_stop = None if is_pred else (sl_audit.get("best_price_stop_pct") or 30.0)
    obs_eq_stop = sl_audit.get("best_equity_stop_pct") or (5.0 if is_pred else 15.0)

    anc = entry_rev.get("passive_anchor_tournament") or {}
    lad = forensics.get("ladder_and_ticks") or {}
    clk = forensics.get("clock_regularity") or {}
    waves = forensics.get("portfolio_waves") or {}
    exit_win = exit_tourn.get("winner") or {}

    # Volatility-aware passive_wick_ladder TP, max_hold_bars & maker-exit calibration (`BUG-V03-B2`)
    win_rets_pct = [
        abs(float(p.return_pct_unlev)) * 100.0
        for p in bundle.positions
        if p.close_ts_ms is not None
        and p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED")
        and p.net_pnl_quote > 0
        and p.return_pct_unlev > 0
    ]
    if exit_win.get("rule") == "H1_fixed_tp" and exit_win.get("calibrated_params"):
        pwl_tp_pct = float(exit_win["calibrated_params"][0])
    elif win_rets_pct:
        pwl_tp_pct = round(max(0.08, min(5.0, float(np.median(win_rets_pct)))), 4)
    else:
        pwl_tp_pct = 1.5

    entry_counts = [int(p.entry_order_count) for p in bundle.positions if p.entry_order_count and p.entry_order_count > 0]
    obs_rungs = int(round(float(np.median(entry_counts)))) if entry_counts else None

    # Hardened caps adapted to strategy archetype & asset class (`v0.3.2` short-gamma structural hardening!)
    is_short_gamma = primary_arch in ("passive_wick_ladder", "mean_reversion_oscillator")
    if is_pred:
        hardened_price_stop = None
        hardened_eq_stop = round(min(4.0, max(1.5, float(obs_eq_stop) * 0.35)), 2)
    elif is_short_gamma:
        # Short-gamma dip-buyers / wick ladders require a wide catastrophe stop (>= 8%) paired with tight structural caps!
        hardened_price_stop = round(
            min(25.0, max(8.0, float(pwl_tp_pct) * 4.0, float(obs_price_stop) * 1.15)), 2
        )
        hardened_eq_stop = round(min(4.0, max(2.0, float(obs_eq_stop) * 0.60)), 2)
    else:
        hardened_price_stop = round(min(18.0, max(3.0, float(obs_price_stop) * 0.55)), 2)
        hardened_eq_stop = round(min(4.0, max(1.5, float(obs_eq_stop) * 0.35)), 2)
    hardened_lev = 1.0 if is_pred else round(min(3.5, max(1.0, float(obs_max_lev) * 0.8)), 2)

    if primary_arch in ("trend_momentum_breakout", "cross_sectional_stat_arb"):
        hardened_max_conc = min(obs_max_conc, max(3, min(15, max(3, hl["unique_symbols"] // 3))))
    elif is_pred:
        hardened_max_conc = min(obs_max_conc, 10)
    else:
        hardened_max_conc = min(obs_max_conc, 3)

    # Honest execution_mode when orders are unobserved (never falsely assert ACTIVE_TAKER_OR_MIXED with 0 orders!)
    if em["covered_positions"] == 0:
        exec_mode = imp_cost.get("implied_execution_role") or "UNOBSERVED_POSITION_ONLY"
    elif em["passive_limit_share"] >= 0.50:
        exec_mode = "PASSIVE_LIMIT"
    else:
        exec_mode = "ACTIVE_TAKER_OR_MIXED"

    # Preserve top inferred entry rules PER DIRECTION (never let flat `[:3]` delete all SHORT rules!)
    raw_rules = entry_rev.get("sparse_candidate_rules", [])
    long_rules = [r for r in raw_rules if r.get("direction") == "LONG"][:3]
    short_rules = [r for r in raw_rules if r.get("direction") == "SHORT"][:3]
    balanced_rules = long_rules + short_rules

    direction_sleeves = entry_rev.get("direction_sleeves") or {}
    if direction_sleeves:
        enabled_dirs = [d for d in ("LONG", "SHORT") if (direction_sleeves.get(d) or {}).get("enabled_in_hardened")]
    else:
        enabled_dirs = [d for d, cnt in (("LONG", hl["long_count"]), ("SHORT", hl["short_count"])) if cnt > 0]

    # Collect top declarative entry filters (zero eval()) from enabled directions
    declarative_filters: list[dict[str, Any]] = []
    for d_list in (long_rules[:1], short_rules[:1]):
        for r in d_list:
            for clause in r.get("filter_clauses") or []:
                if (not enabled_dirs) or (clause.get("direction") in enabled_dirs):
                    declarative_filters.append(dict(clause))

    hardened_spec: dict[str, Any] = {
        "description": "Production-safe variant enforcing hard stops, daily drawdown circuit breaker, and exposure caps.",
        "enabled_directions": enabled_dirs,
        "price_stop_pct": hardened_price_stop,
        "per_position_equity_stop_pct": hardened_eq_stop,
        "max_concurrent_positions": hardened_max_conc,
        "max_gross_leverage": hardened_lev,
        "daily_drawdown_halt_pct": 5.0,
        "max_loss_hold_hours": None if is_pred else (12.0 if (hl["median_hold_sec"] or 0) < 14400 else 72.0),
        "reentry_cooldown_after_stop_min": 360,
    }
    if is_short_gamma:
        hardened_spec["short_gamma_warning"] = (
            "Tight fixed price stops invert short-gamma dip/wick-ladder expectancy by stopping out at wick peaks; "
            "pair a wide catastrophe stop (>= 8%) with strict structural caps (max_rungs, margin_per_rung_cap, daily_drawdown_halt)."
        )
        hardened_spec["max_rungs_per_position"] = min(5, max(1, int(obs_rungs or 5)))
        hardened_spec["margin_per_rung_cap_pct_equity"] = 0.15
    if is_pred:
        hardened_spec["max_per_event_exposure_pct_equity"] = 5.0
        hardened_spec["fractional_kelly_cap"] = 0.25

    bar_secs = [infer_bar_interval_sec(df) for df in (bundle.market_ohlcv or {}).values() if df is not None and not df.empty]
    med_bar_sec = float(np.median(bar_secs)) if bar_secs else 60.0
    if exit_win.get("rule") == "H5_fixed_hold_time" and exit_win.get("calibrated_params"):
        hold_min = float(exit_win["calibrated_params"][0])
        pwl_max_hold_bars: int | None = max(2, min(1440, int(round(hold_min * 60.0 / max(med_bar_sec, 1.0)))))
    elif hl.get("median_hold_sec") is not None and float(hl["median_hold_sec"]) > 0:
        pwl_max_hold_bars = max(2, min(1440, int(round(float(hl["median_hold_sec"]) * 3.0 / max(med_bar_sec, 1.0)))))
    else:
        pwl_max_hold_bars = None

    med_maker = em.get("median_maker_ratio")
    pwl_exit_order_type = (
        "MAKER"
        if (float(twap.get("market_close_share", 1.0)) < 0.25 and med_maker is not None and float(med_maker) >= 0.85)
        else "TAKER"
    )

    xs_top_k = int(waves.get("fixed_k_mode") or 5)
    xs_hyst_buf = max(3, int(round(xs_top_k * 0.6)))
    xs_keep_rank = xs_top_k + xs_hyst_buf

    cta_prim, cta_prim_audit = _select_cta_entry_primitive(bundle)

    kernel_params: dict[str, Any] = {
        "passive_wick_ladder": {
            "near_offset_pct": float(anc.get("median_near_offset_pct") or 1.5),
            "rung_step_pct": float(lad.get("median_step_pct") or 0.5),
            "max_rungs": int(hardened_spec.get("max_rungs_per_position", 5)),
            "tp_pct": pwl_tp_pct,
            "max_hold_bars": pwl_max_hold_bars,
            "exit_order_type": pwl_exit_order_type,
        },
        "cross_sectional_rotational": {
            "top_k_long": xs_top_k,
            "top_k_short": xs_top_k,
            "keep_rank": xs_keep_rank,
            "hysteresis_buffer": xs_hyst_buf,
            "min_history_days": 30,
            "gross_leverage": 0.5,
            "per_leg_stop_pct": 25.0,
            "target_ann_vol_pct": 10.0,
            "dd_throttle_pct": 5.0,
            "rebalance_hour_utc": int(round(clk["dominant_utc_phase_hour"])) % 24
            if clk.get("dominant_utc_phase_hour") is not None
            else 0,
            "factor": "vol_adj_skip14_2",
            "weighting": "inv_vol",
        },
        "asymmetric_cta": {
            "entry_primitive": cta_prim,
            "entry_primitive_audit": cta_prim_audit,
            "entry_lookback": 20,
            "init_sl_atr": 2.0,
            "trail_arm_atr": 1.5,
            "trail_dist_atr": 2.5,
            "risk_budget_pct": 1.0,
            "enable_pyramiding": bool((hl.get("pyramiding_index_mean_pct") or 0.0) >= 0.0),
            "forbid_averaging_down": True,
        },
    }

    return {
        "archetype": primary_arch,
        "runner_up_archetype": botness["runner_up_archetype"],
        "sizing_law": sz["dominant_sizing_law"],
        "execution_mode": exec_mode,
        "exit_slicing": {
            "uses_twap_clips": twap["positions_with_3plus_equal_market_clips"] >= 3,
            "median_clips": twap["median_clips_when_sliced"],
            "median_clip_gap_sec": twap["median_adjacent_market_gap_sec"],
        },
        "direction_sleeves": direction_sleeves,
        "entry_filters": declarative_filters,
        "best_inferred_entry_rules": balanced_rules,
        "best_inferred_entry_rules_by_direction": {
            "LONG": long_rules,
            "SHORT": short_rules,
        },
        "best_inferred_anchor_model": anc.get("best_anchor_model"),
        "best_inferred_exit_rule": exit_tourn.get("winner"),
        "kernel_params": kernel_params,
        "faithful_spec": {
            "description": "Replicates observed behavior including loose/absent stops and observed leverage.",
            "enabled_directions": [d for d, cnt in (("LONG", hl["long_count"]), ("SHORT", hl["short_count"])) if cnt > 0],
            "price_stop_pct": round(float(obs_price_stop), 2) if obs_price_stop is not None else None,
            "per_position_equity_stop_pct": round(float(obs_eq_stop), 2),
            "max_concurrent_positions": obs_max_conc,
            "max_gross_leverage": round(float(obs_max_lev), 2),
            "daily_drawdown_halt_pct": None,
            "max_loss_hold_hours": None,
        },
        "hardened_spec": hardened_spec,
    }


def run_exit_and_risk_reverse(
    bundle: LedgerBundle,
    forensics: dict[str, Any],
    botness: dict[str, Any],
    entry_rev: dict[str, Any],
) -> dict[str, Any]:
    """Run purged chronological Train/Holdout Exit-Trigger Tournament (H1-H7) + Stop-Loss Audit + Dual Specs."""
    closed = [
        p
        for p in bundle.positions
        if (
            p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED")
            or (p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED") and p.close_ts_ms is not None)
        )
        and p.avg_entry_price > 0
    ]
    sl_audit = _stop_loss_basis_audit(closed)

    ind_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
    ohlcv_closed: list[CanonicalPosition] = []
    for p in closed:
        if p.canonical_symbol not in ind_cache:
            df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
            if df is not None and len(df) >= 20:
                ind_cache[p.canonical_symbol] = _precompute_symbol_indicators(df)
        if p.canonical_symbol in ind_cache:
            ohlcv_closed.append(p)

    if len(ohlcv_closed) < 9:
        res = {
            "status": "NO_OR_LIMITED_OHLCV",
            "train_n": 0,
            "holdout_n": 0,
            "winner": None,
            "tournament": [],
            "stop_loss_audit": sl_audit,
        }
        res["dual_spec"] = synthesize_faithful_vs_hardened_spec(bundle, forensics, botness, entry_rev, res)
        return res

    ohlcv_closed.sort(key=lambda p: p.open_ts_ms)
    cut = int(len(ohlcv_closed) * 2 / 3)
    train_pos = ohlcv_closed[:cut]
    holdout_pos = ohlcv_closed[cut:]
    hold_start = holdout_pos[0].open_ts_ms
    train_pos = [p for p in train_pos if (p.close_ts_ms or 0) <= hold_start]
    if len(train_pos) < 4:
        train_pos = ohlcv_closed[:cut]

    # Extend H5 hold grid dynamically from 1m..72h + observed training median hold
    tr_holds_min = [
        (p.hold_duration_sec / 60.0)
        for p in train_pos
        if p.hold_duration_sec is not None and p.hold_duration_sec > 0
    ]
    h5_vals = [1.0, 5.0, 30.0, 120.0, 720.0, 1440.0, 2880.0, 4320.0]
    if tr_holds_min:
        med_m = round(float(np.median(tr_holds_min)), 1)
        if med_m >= 0.5 and med_m not in h5_vals:
            h5_vals.append(med_m)
    h5_grid = [(m,) for m in sorted(set(h5_vals))]

    grids: list[tuple[str, list[tuple[float, ...]]]] = [
        ("H1_fixed_tp", [(v,) for v in (0.75, 1.5, 2.5, 3.5, 5.0)]),
        ("H2_arm_trail", [(a, t) for a in (1.0, 2.0, 3.5) for t in (0.3, 0.6, 1.2)]),
        ("H3_mean_reversion_ema20", [(v,) for v in (0.0, 0.3, 1.0)]),
        ("H4_time_decay_tp", [(4.0, 1.5, 30.0), (3.0, 1.0, 60.0), (5.0, 2.0, 60.0)]),
        ("H5_fixed_hold_time", h5_grid),
        ("H6_atr_trail", [(1.5, 1.0, 1.5), (2.0, 1.5, 2.0), (2.5, 2.0, 2.5), (3.0, 2.5, 3.0)]),
        ("H7_sl_tp_bracket", [(2.0, 4.0), (3.0, 6.0), (5.0, 10.0), (8.0, 4.0)]),
    ]

    tourn_rows: list[dict[str, Any]] = []
    for rname, param_grid in grids:
        best_p = param_grid[0]
        best_tr = None
        for par in param_grid:
            tr_res = _eval_exit_rule_on_positions(train_pos, ind_cache, rname, par)
            if best_tr is None or tr_res["score"] < best_tr["score"]:
                best_tr = tr_res
                best_p = par
        ho_res = _eval_exit_rule_on_positions(holdout_pos, ind_cache, rname, best_p)
        tourn_rows.append(
            {
                "rule": rname,
                "calibrated_params": list(best_p),
                "train_score": best_tr["score"] if best_tr else None,
                "holdout_evaluated": ho_res["evaluated"],
                "holdout_triggered": ho_res["triggered"],
                "holdout_joint_60s_1pp": ho_res["joint_60s_1pp_hits"],
                "joint_time_tol_sec": ho_res["joint_time_tol_sec"],
                "holdout_timing_err_p50_sec": ho_res["timing_err_p50_sec"],
                "holdout_return_err_p50_pp": ho_res["return_err_p50_pp"],
                "holdout_score": ho_res["score"],
            }
        )

    tourn_rows.sort(key=lambda r: r["holdout_score"])
    winner = tourn_rows[0] if tourn_rows else None
    best_hit_rate = (
        winner["holdout_joint_60s_1pp"] / max(1, winner["holdout_evaluated"])
        if winner
        else 0.0
    )
    out = {
        "status": "COMPLETED",
        "train_n": len(train_pos),
        "holdout_n": len(holdout_pos),
        "winner": winner,
        "exit_trigger_identified": bool(best_hit_rate >= 0.25),
        "tournament": tourn_rows,
        "stop_loss_audit": sl_audit,
    }
    out["dual_spec"] = synthesize_faithful_vs_hardened_spec(bundle, forensics, botness, entry_rev, out)
    return out
