"""General Bot-ness Gate & Multi-Family Systematic Strategy Archetype Classifier."""

from __future__ import annotations

from typing import Any

from rea_quant.schema import LedgerBundle


def _classify_prediction_sleeve(symbol: str, market_group_id: str | None) -> str:
    """Segment prediction-market contracts by structural contract type (zero hardcoded league/entity names)."""
    low = (symbol or "").lower()
    if "total-" in low or ":over" in low or ":under" in low:
        return "Totals_OU"
    if "spread-" in low or "handicap" in low:
        return "Spread_Handicap"
    if "draw" in low or ":yes" in low or ":no" in low:
        return "Binary_YesNo"
    if market_group_id and market_group_id != symbol.split(":")[0]:
        return "Event_MultiLine"
    return "Directional_Winner"


def score_botness_and_archetype(
    bundle: LedgerBundle,
    forensics: dict[str, Any],
    markout: dict[str, Any],
    decomp: dict[str, Any],
) -> dict[str, Any]:
    """Compute a general programmatic Bot-ness Score (0-100) and multi-family archetype probability mix.

    Works across ALL quant families (Trend/CTA, Mean-Reversion, Passive Ladder, Grid/MM,
    Funding Carry, Cross-Sectional Stat-Arb [L/S & Long-Only Rotational], Event/Latency,
    Prediction-Market Directional Sharp & Paired Arb) and honestly rejects discretionary/manual
    accounts (`DISCRETIONARY_NO_BOT_FINGERPRINT`).
    """
    hl = forensics["headline"]
    clk = forensics["clock_regularity"]
    em = forensics["execution_modes"]
    lad = forensics["ladder_and_ticks"]
    sz = forensics["sizing_law"]
    twap = forensics["exit_slicing"]
    sib = forensics["sibling_sync"]
    conc = forensics["concurrency_and_exposure"]
    waves = forensics.get("portfolio_waves") or {}
    rec = forensics.get("reconciliation") or {}
    plat = forensics.get("platform_summary") or {}

    is_pred_book = bool(bundle.positions) and all(p.asset_class == "prediction" for p in bundle.positions)
    scoring_mode = "FULL_ORDER_TAPE" if em["covered_positions"] >= 5 else "POSITION_ONLY"

    # --- 1. Multi-Axis Bot-ness Score (0..100) ---
    evidence_breakdown: dict[str, float] = {}

    # Axis A: Clock / Rayleigh Phase / REST Burst / Close-Bar Clock / Multi-Symbol Wave Timing (0..25)
    c_pts = 0.0
    if clk["strongest_period"] and clk["boundary_lift"] >= 4.0:
        c_pts = max(c_pts, min(25.0, 12.0 + 13.0 * clk["clock_score"]))
    if clk.get("rayleigh_best_period") and clk.get("rayleigh_R", 0.0) >= 0.45 and clk.get("rayleigh_p", 1.0) < 1e-4:
        c_pts = max(c_pts, min(22.0, 10.0 + 15.0 * float(clk["rayleigh_R"])))
    if clk["tied_order_ms_share"] >= 0.20:
        c_pts = max(c_pts, min(22.0, 25.0 * clk["tied_order_ms_share"]))
    if clk.get("rest_api_burst_share", 0.0) >= 0.30 and hl["total_fills"] >= 30:
        c_pts = max(c_pts, min(22.0, 8.0 + 20.0 * float(clk["rest_api_burst_share"])))
    if clk.get("close_hourly_post_boundary_rate", 0.0) >= 0.32 and clk.get("close_hourly_lift", 1.0) >= 3.5:
        c_pts = max(c_pts, min(18.0, 6.0 + 24.0 * float(clk["close_hourly_post_boundary_rate"])))
    if waves.get("multi_symbol_wave_count", 0) >= 5 and waves.get("multi_symbol_wave_share", 0.0) >= 0.45:
        c_pts = max(c_pts, min(22.0, 10.0 + 14.0 * float(waves["multi_symbol_wave_share"])))
    if (
        clk.get("same_sec_order_burst_share", 0.0) >= 0.15
        and hl.get("logical_orders_count", 0) >= 80
        and em.get("logical_orders_per_day", 0.0) >= 5.0
    ):
        c_pts = max(c_pts, min(18.0, 8.0 + 25.0 * float(clk["same_sec_order_burst_share"])))

    # Strict 3-way anti-gaming off-:00 daily/periodic cron gate (`v0.4.1`):
    # Requires count >= 30, R >= 0.85, p < 1e-10, AND distinct_utc_days >= 10 (blocks 1-2 day manual bursts!)
    lo_cnt = int(clk.get("logical_order_count") or 0)
    lo_R = float(clk.get("logical_order_rayleigh_R") or 0.0)
    lo_p = float(clk.get("logical_order_rayleigh_p", 1.0))
    lo_days = int(clk.get("logical_order_distinct_utc_days") or 0)
    pos_cnt = int(clk.get("sample_n") or 0)
    pos_R = float(clk.get("rayleigh_R") or 0.0)
    pos_p = float(clk.get("rayleigh_p", 1.0))
    pos_days = int(clk.get("position_distinct_utc_days") or 0)

    strong_lo_cron = (lo_cnt >= 30) and (lo_R >= 0.85) and (lo_p < 1e-10) and (lo_days >= 10)
    strong_pos_cron = (
        scoring_mode == "POSITION_ONLY"
        and bool(clk.get("rayleigh_best_period"))
        and (pos_cnt >= 30)
        and (pos_R >= 0.85)
        and (pos_p < 1e-10)
        and (pos_days >= 10)
    )
    if strong_lo_cron or strong_pos_cron:
        c_pts = max(c_pts, 32.0)
        axis_a_cap = 32.0
    else:
        axis_a_cap = 25.0
    evidence_breakdown["clock_and_batch_timing"] = round(min(axis_a_cap, c_pts), 1)

    # Axis B: Passive Resting / Limit-Order Systematic Execution (0..20)
    p_pts = 0.0
    if em["covered_positions"] >= 5 and em["passive_limit_share"] >= 0.60:
        p_pts = min(20.0, 20.0 * em["passive_limit_share"])
    elif (
        (em["median_maker_ratio"] or 0.0) >= 0.70
        and (em["covered_positions"] >= 20 or em.get("logical_orders_per_day", 0.0) >= 1.5)
    ):
        # Guard: low-frequency discretionary whales with resting TP limits (<1.5 orders/day) do NOT get bot points!
        p_pts = min(18.0, 18.0 * float(em["median_maker_ratio"]))
    evidence_breakdown["passive_execution_discipline"] = round(p_pts, 1)

    # Axis C: Price Lattice & Round-Number Tick Front-Running (0..25)
    l_pts = 0.0
    has_valid_lattice = (
        lad["testable_3plus_batches"] >= 3
        and (lad.get("median_step_pct") or 0.0) >= 0.005
    )
    if has_valid_lattice and lad["lattice_conformity_ratio"] >= 0.45:
        l_pts += min(16.0, 16.0 * lad["lattice_conformity_ratio"])
    if lad["front_run_10tick_total"] >= 10 and lad["front_run_10tick_rate"] >= 0.55:
        l_pts += min(9.0, 9.0 * (lad["front_run_10tick_rate"] - 0.30) / 0.50)
    evidence_breakdown["lattice_and_tick_precision"] = round(l_pts, 1)

    # Axis D: Deterministic Sizing Law (0..20)
    s_pts = 0.0
    dom_sz = sz["dominant_sizing_law"]
    within_wave_cv = waves.get("median_within_wave_notional_cv")
    if dom_sz == "discrete_notional_tiers":
        s_pts = min(20.0, 20.0 * sz["discrete_tier_coverage"])
    elif dom_sz == "constant_equity_fraction":
        s_pts = 20.0 if (within_wave_cv is not None and within_wave_cv <= 0.01) else 18.0
    elif dom_sz == "constant_margin_equity_fraction":
        s_pts = 18.0
    elif dom_sz in ("progressive_linear_ramp", "progressive_geometric_martingale", "winner_pyramiding_scale_in"):
        s_pts = 16.0
    elif dom_sz == "constant_notional":
        s_pts = 18.0
    elif dom_sz == "inverse_volatility_risk_budget":
        s_pts = 15.0
    elif dom_sz == "fixed_base_quantity_batches":
        s_pts = 15.0
    elif sz["discrete_tier_coverage"] >= 0.40 and sz["sample_n"] >= 30:
        # Smooth ramp above 40% discrete tier coverage (avoids binary 55% cliff)
        s_pts = min(14.0, 16.0 * sz["discrete_tier_coverage"])
    elif sz["notional_cv"] < 0.35:
        s_pts = 10.0
    evidence_breakdown["deterministic_sizing_law"] = round(s_pts, 1)

    # Axis E: Programmatic Exit Slicing / TWAP Cadence (0..18)
    t_pts = 0.0
    if twap["positions_with_3plus_equal_market_clips"] >= 3:
        t_pts += min(12.0, 4.0 * twap["positions_with_3plus_equal_market_clips"])
    if twap["div10_twap_matches"] >= 2:
        t_pts += 6.0
    evidence_breakdown["exit_slicing_twap"] = round(min(18.0, t_pts), 1)

    # Axis F: Cross-Account / Fixed-K Portfolio / Treasury / Correlated Group Sync (0..20)
    sync_pts = 0.0
    if sib.get("available") and sib.get("matched_pairs", 0) >= 5:
        sync_pts = max(sync_pts, min(20.0, 10.0 + 10.0 * float(sib.get("main_match_rate", 0.0))))
    if conc["simultaneous_long_short_rate"] >= 0.45 and conc["peak_concurrent_positions"] >= 4:
        sync_pts = max(sync_pts, 14.0)
    if (
        (waves.get("fixed_k_mode") or 0) >= 3
        and waves.get("fixed_k_concurrency_purity", 0.0) >= 0.70
        and hl["unique_symbols"] >= 6
    ):
        sync_pts = max(sync_pts, min(18.0, 8.0 + 10.0 * float(waves["fixed_k_concurrency_purity"])))
    # Automated on-chain collateral treasury (MERGE -> TRADE median <= 300s, n >= 10)
    t_med = rec.get("treasury_merge_to_trade_median_sec")
    t_n = rec.get("treasury_merge_to_trade_n", 0)
    if t_med is not None and t_med <= 300.0 and t_n >= 10:
        sync_pts = max(sync_pts, 15.0)
    # Correlated multi-contract event sweeps (e.g. prediction markets sweeping 2-6 lines in <60s)
    if waves.get("correlated_group_count", 0) >= 15 and waves.get("correlated_group_sweep_share", 0.0) >= 0.30:
        sync_pts = max(sync_pts, min(16.0, 6.0 + 18.0 * float(waves["correlated_group_sweep_share"])))
    evidence_breakdown["cross_account_or_portfolio_sync"] = round(min(20.0, sync_pts), 1)

    # Axis G: Systematic Trade Rule / Carry Footprint (0..15)
    sys_pts = 0.0
    if abs(hl["carry_pnl_share"]) >= 0.45 and (hl["median_hold_sec"] or 0) >= 14_400:
        sys_pts += 15.0
    elif (
        decomp["entry_alpha"].get("evaluated_n", 0) >= 20
        and (decomp["entry_alpha"].get("stale_shift_p_value") or 1.0) <= 0.05
    ):
        sys_pts += 12.0
    elif hl["closed_positions"] >= 40 and hl["profit_factor"] >= 1.25 and hl["daily_sharpe_ann"] >= 1.5:
        sys_pts += 9.0
    elif hl["closed_positions"] >= 40 and hl["profit_factor"] >= 1.6 and hl["daily_sharpe_ann"] >= 1.2:
        sys_pts += 8.0
    # Dynamic sizing alpha credit (`v0.4.1`, 3-way guarded: p <= 0.02, closed_positions >= 25, spread >= +1.0pp, cap <= 10.0)
    sa = decomp.get("sizing_alpha") or {}
    sa_p = sa.get("size_permutation_p_value")
    if sa_p is None:
        sa_p = sa.get("size_permutation_p")
    sa_cov = sa.get("sizing_cov_delta")
    if (
        sa_cov is None
        and sa.get("actual_weighted_return_sum") is not None
        and sa.get("equal_notional_return_sum") is not None
    ):
        sa_cov = float(sa["actual_weighted_return_sum"]) - float(sa["equal_notional_return_sum"])
    if sa_cov is not None:
        sa_spread_pp = float(sa_cov) * 100.0
    elif sa.get("actual_sizing_return") is not None and sa.get("equal_notional_return") is not None:
        sa_spread_pp = float(sa["actual_sizing_return"]) - float(sa["equal_notional_return"])
    else:
        sa_spread_pp = 0.0
    if (
        sa_p is not None
        and float(sa_p) <= 0.02
        and int(hl.get("closed_positions", 0)) >= 25
        and sa_spread_pp >= 1.0
    ):
        sa_pts = min(10.0, 6.0 + min(4.0, 0.4 * sa_spread_pp))
        sys_pts = min(15.0, sys_pts + sa_pts)
    evidence_breakdown["statistical_systematic_signal"] = round(min(15.0, sys_pts), 1)

    raw_total = sum(evidence_breakdown.values())
    has_api_key_tag = bool(plat.get("apiKeyTag"))
    # Capped venue-provenance corroboration: ONLY adds +5 if execution forensics ALREADY show >= 15 pts!
    if has_api_key_tag and raw_total >= 15.0:
        evidence_breakdown["venue_api_corroboration"] = 5.0
        raw_total += 5.0

    # Mechanical Execution Axis Cap (`RFC-BOTNESS-UI-TERMINAL-06`):
    # Pure UI-preset clickers with 0.0 across ALL 5 mechanical execution axes (and no API-key trade tag)
    # cannot cross into LIKELY_SYSTEMATIC_OR_SEMI_AUTO purely from fixed-button sizing + lucky PF/sizing streaks!
    mechanical_axes = (
        "clock_and_batch_timing",
        "passive_execution_discipline",
        "lattice_and_tick_precision",
        "exit_slicing_twap",
        "cross_account_or_portfolio_sync",
    )
    has_mechanical_axis = any(float(evidence_breakdown.get(k, 0.0)) > 0.0 for k in mechanical_axes)
    bot_warnings: list[str] = []

    bot_score = min(100.0, raw_total)
    if (not has_mechanical_axis) and (not has_api_key_tag):
        bot_score = min(bot_score, 29.0)
        bot_warnings.append("NO_MECHANICAL_EXECUTION_AXIS")

    if bot_score >= 55.0:
        bot_verdict = "CONFIRMED_SYSTEMATIC_BOT"
    elif bot_score >= 30.0:
        bot_verdict = "LIKELY_SYSTEMATIC_OR_SEMI_AUTO"
    else:
        bot_verdict = "DISCRETIONARY_NO_BOT_FINGERPRINT"

    # --- 2. Multi-Family General Archetype Probability Scoring (ZERO venue-name hardcoding!) ---
    raw_scores: dict[str, float] = {
        "passive_wick_ladder": 0.05,
        "trend_momentum_breakout": 0.05,
        "mean_reversion_oscillator": 0.05,
        "grid_market_making": 0.05,
        "funding_carry_arb": 0.05,
        "cross_sectional_stat_arb": 0.05,
        "event_latency_arb": 0.05,
    }
    if is_pred_book:
        raw_scores["prediction_directional_sharp"] = 0.05
        raw_scores["prediction_paired_arb"] = 0.05

    # Passive Wick-Trap Ladder
    if em["covered_positions"] >= 5 and em["passive_limit_share"] >= 0.50:
        raw_scores["passive_wick_ladder"] += 1.6
    if has_valid_lattice and lad["multi_rung_batches"] >= 3 and lad["lattice_conformity_ratio"] >= 0.40:
        raw_scores["passive_wick_ladder"] += 2.2
    if lad["front_run_10tick_rate"] >= 0.55 and lad["front_run_10tick_total"] >= 10:
        raw_scores["passive_wick_ladder"] += 1.0
    if twap["positions_with_3plus_equal_market_clips"] >= 3:
        raw_scores["passive_wick_ladder"] += 0.9
    if hl["win_rate"] >= 0.75 and not is_pred_book:
        raw_scores["passive_wick_ladder"] += 0.8
    mk60 = next((r["all_median_pct"] for r in markout["markout_table"] if r["horizon_sec"] == 60), None)
    if mk60 is not None and mk60 >= 0.8 and not is_pred_book:
        raw_scores["passive_wick_ladder"] += 1.2

    # Trend / Momentum Breakout (guarded by covered_positions >= 5!)
    payoff = hl["payoff_ratio"] or 1.0
    pre_5m = markout.get("pre_fill_5m_aligned_return_median_pct")
    if em["covered_positions"] >= 5 and em["passive_limit_share"] <= 0.30 and (em["median_maker_ratio"] or 0.0) <= 0.45:
        raw_scores["trend_momentum_breakout"] += 1.2
    if 0.15 <= hl["win_rate"] <= 0.62 and payoff >= 1.25 and not is_pred_book:
        raw_scores["trend_momentum_breakout"] += 1.8
    if (
        hl["win_median_hold_sec"]
        and hl["loss_median_hold_sec"]
        and hl["win_median_hold_sec"] > hl["loss_median_hold_sec"] * 1.15
        and not is_pred_book
    ):
        raw_scores["trend_momentum_breakout"] += 1.5
    if pre_5m is not None and pre_5m > 0.12 and not is_pred_book:
        raw_scores["trend_momentum_breakout"] += 1.4
    if (hl.get("pyramiding_index_mean_pct") or 0.0) >= 0.30:
        raw_scores["trend_momentum_breakout"] += 0.9

    # Mean-Reversion Oscillator (non-ladder)
    if 0.55 <= hl["win_rate"] <= 0.82 and lad["multi_rung_batches"] < 3 and not is_pred_book:
        raw_scores["mean_reversion_oscillator"] += 1.2
    if pre_5m is not None and pre_5m < -0.15 and not is_pred_book:
        raw_scores["mean_reversion_oscillator"] += 1.6

    # Grid / Market-Making
    if (em["median_maker_ratio"] or 0.0) >= 0.80 and has_valid_lattice and lad["lattice_conformity_ratio"] >= 0.65:
        raw_scores["grid_market_making"] += 1.4
    if hl["long_count"] > 0 and hl["short_count"] > 0:
        bal = min(hl["long_count"], hl["short_count"]) / max(hl["long_count"], hl["short_count"])
        if bal >= 0.65 and (em["median_maker_ratio"] or 0.0) >= 0.75:
            raw_scores["grid_market_making"] += 1.3

    # Funding / Carry Arb
    if abs(hl["carry_pnl_share"]) >= 0.40:
        raw_scores["funding_carry_arb"] += 3.5
    if (hl["median_hold_sec"] or 0) >= 21_600 and abs(hl["carry_pnl_share"]) >= 0.20:
        raw_scores["funding_carry_arb"] += 1.8

    # Cross-Sectional / Clock-Rebalanced Stat-Arb (BOTH Market-Neutral L/S AND Long-Only/Short-Only Rotational!)
    portfolio_style: str | None = None
    if conc["simultaneous_long_short_rate"] >= 0.45 and conc["peak_concurrent_positions"] >= 4:
        raw_scores["cross_sectional_stat_arb"] += 2.2
        portfolio_style = "market_neutral_ls"
    if (
        clk["strongest_period"] in ("1h_boundary", "4h_boundary", "1d_utc_boundary")
        or (clk.get("rayleigh_best_period") in ("4h_phase", "24h_utc_phase") and clk.get("rayleigh_R", 0.0) >= 0.45)
    ) and hl["unique_symbols"] >= 4 and not is_pred_book:
        raw_scores["cross_sectional_stat_arb"] += 2.0
    if (
        hl["unique_symbols"] >= 8
        and conc["peak_concurrent_positions"] >= 4
        and (
            waves.get("multi_symbol_wave_share", 0.0) >= 0.45
            or waves.get("fixed_k_concurrency_purity", 0.0) >= 0.70
            or (within_wave_cv is not None and within_wave_cv <= 0.02)
        )
        and not is_pred_book
    ):
        raw_scores["cross_sectional_stat_arb"] += 3.2
        if portfolio_style is None:
            if hl["short_count"] == 0:
                portfolio_style = "long_only_rotational"
            elif hl["long_count"] == 0:
                portfolio_style = "short_only_rotational"
            else:
                portfolio_style = "directional_rotational"

    # Event / Latency Arb (strictly earned via fast copy-decay / short hold — ZERO venue-name bias!)
    if (
        markout.get("alpha_half_life_sec") is not None
        and markout["alpha_half_life_sec"] <= 60.0
        and (hl["median_hold_sec"] or 9999) < 180
    ):
        raw_scores["event_latency_arb"] += 2.4

    # Prediction-Market Families (general mechanics on [0, 1] binary contracts)
    if is_pred_book:
        pcal = (decomp.get("sizing_alpha") or {}).get("prediction_calibration") or {}
        if hl["short_count"] == 0 and hl["closed_positions"] >= 20:
            raw_scores["prediction_directional_sharp"] += 2.4
        if (pcal.get("share_weighted_edge_pp") or 0.0) >= 1.0:
            raw_scores["prediction_directional_sharp"] += 1.6
        if waves.get("correlated_group_sweep_share", 0.0) >= 0.25:
            raw_scores["prediction_directional_sharp"] += 1.2
        if (hl.get("rebates_and_yield_usd") or 0.0) > 100.0:
            raw_scores["prediction_directional_sharp"] += 0.8
        # Paired arb if meaningful paired MERGE exits on traded conditions
        merge_fills = sum(1 for f in bundle.fills if f.event_type in ("MERGE", "CONVERT"))
        if merge_fills >= 10 and merge_fills >= len(bundle.fills) * 0.15:
            raw_scores["prediction_paired_arb"] += 3.2

    if bot_verdict == "DISCRETIONARY_NO_BOT_FINGERPRINT":
        primary = "discretionary_or_unobservable"
        mix = {"discretionary_or_unobservable": 0.85}
        runner_up = max(raw_scores, key=raw_scores.get)
        mix[runner_up] = 0.15
        confidence = 0.85
    else:
        tot = sum(raw_scores.values())
        probs = {k: round(v / tot, 3) for k, v in sorted(raw_scores.items(), key=lambda kv: kv[1], reverse=True)}
        ordered = list(probs.items())
        primary = ordered[0][0]
        runner_up = ordered[1][0]
        confidence = ordered[0][1]
        mix = {k: v for k, v in ordered[:3]}

    # --- 3. Domain-Aware Sub-Sleeve Segmentation ---
    majors = {"BTCUSDT", "ETHUSDT", "BTC-USD", "ETH-USD", "BTC", "ETH"}
    sleeves: dict[str, dict[str, Any]] = {}
    for p in bundle.positions:
        if p.close_ts_ms is None and p.status not in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED"):
            continue
        if p.status == "TRANSFERRED_OUT":
            continue
        if p.asset_class == "prediction":
            key = _classify_prediction_sleeve(p.canonical_symbol, p.market_group_id)
        elif p.asset_class == "hip3_perp":
            key = f"HIP3_{p.direction}"
        else:
            tier = "Major" if p.canonical_symbol in majors else "Alt_or_Other"
            key = f"{tier}_{p.direction}"
        s = sleeves.setdefault(key, {"positions": 0, "wins": 0, "net_pnl_usd": 0.0, "symbols": set()})
        s["positions"] += 1
        if p.net_pnl_quote > 0:
            s["wins"] += 1
        s["net_pnl_usd"] += p.net_pnl_quote
        s["symbols"].add(p.canonical_symbol)

    sleeve_list = []
    tot_pnl = hl["net_pnl_usd"] or 1.0
    for k, s in sorted(sleeves.items(), key=lambda kv: kv[1]["positions"], reverse=True):
        sleeve_list.append(
            {
                "sleeve": k,
                "positions": s["positions"],
                "wins": s["wins"],
                "losses": s["positions"] - s["wins"],
                "win_rate": round(s["wins"] / max(1, s["positions"]), 4),
                "net_pnl_usd": round(s["net_pnl_usd"], 2),
                "pnl_share": round(s["net_pnl_usd"] / tot_pnl, 4) if abs(tot_pnl) > 1e-6 else 0.0,
                "unique_symbols": len(s["symbols"]),
            }
        )

    out: dict[str, Any] = {
        "bot_score": round(bot_score, 1),
        "verdict": bot_verdict,
        "scoring_mode": scoring_mode,
        "evidence_breakdown": evidence_breakdown,
        "warnings": bot_warnings,
        "primary_archetype": primary,
        "runner_up_archetype": runner_up,
        "primary_confidence": confidence,
        "archetype_mix": mix,
        "sleeves": sleeve_list,
    }
    if portfolio_style:
        out["portfolio_style"] = portfolio_style
    if (rec.get("treasury_split_merge_count") or 0) > 0:
        out["auxiliary_sleeve"] = "delta_neutral_yield_treasury"
    return out
