"""Deterministic Feasibility, Data-Granularity & Institutional Infrastructure Barrier Gate (`v0.3.3`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rea_quant.ingest.market_data import lookup_market_df
from rea_quant.schema import LedgerBundle

EXTERNAL_FEED_VENUES = frozenset({"polymarket", "kalshi", "prediction_market"})
REBATE_CASHFLOW_TYPES = frozenset({"MAKER_REBATE", "TAKER_REBATE", "FEE_REBATE", "REWARD"})
_TRUNCATED_HOLD_FLAGS = frozenset({"mid_position_truncated_open", "truncated_start_carry_in"})


def _extract_maker_share(bundle: LedgerBundle, forensics: dict[str, Any]) -> float | None:
    """Extract observed maker liquidity share from execution forensics or raw fills (never fabricated)."""
    em = forensics.get("execution_modes") or forensics.get("execution") or forensics.get("order_forensics") or {}
    if em.get("median_maker_ratio") is not None:
        return float(em["median_maker_ratio"])
    if int(em.get("covered_positions") or 0) > 0 and em.get("passive_limit_share") is not None:
        return float(em["passive_limit_share"])
    if bundle.fills:
        known = [f for f in bundle.fills if str(f.liquidity_role or "").upper() in ("MAKER", "TAKER")]
        if known:
            return sum(1 for f in known if str(f.liquidity_role).upper() == "MAKER") / len(known)
    return None


def compute_feasibility_and_barriers(
    bundle: LedgerBundle,
    forensics: dict[str, Any],
    markout: dict[str, Any],
    decomp: dict[str, Any],
    botness: dict[str, Any],
    obs: dict[str, Any],
    universe_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify strategy replication feasibility into 4 explicit tiers with actionable barrier telemetry.

    Tiers:
    - `REJECTED_DISCRETIONARY` (`BLACK`, `requires_user_confirmation=True`): discretionary or purely unobservable.
    - `HIGH_INSTITUTIONAL_BARRIER` (`RED`, `requires_user_confirmation=True`): L2 queue-priority maker, VIP rebate
      dependency, or external paid feed required.
    - `MEDIUM_NEEDS_TICK_DATA` (`YELLOW`, `requires_user_confirmation=True`): sub-minute latency / tick data needed,
      or missing OHLCV / survivorship-biased universe requiring user confirmation before heavy downloads.
    - `LOW_RETAIL_VIABLE` (`GREEN`, `requires_user_confirmation=False`): retail-viable on standard bar-level data.
    """
    hl = (forensics or {}).get("headline") or {}
    rec = (forensics or {}).get("reconciliation") or {}
    meta = bundle.metadata or {}
    u_audit = universe_audit or {}
    obs_d = obs or {}
    bot_d = botness or {}

    # 1. Observed holding-time metrics from closed positions (keep truncated opens in PnL/fee totals,
    #    exclude only from hold-duration metrics per `RFC-OBS-TRUNC-RED-08`)
    closed = [
        p
        for p in bundle.positions
        if p.close_ts_ms is not None and p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED")
    ]
    hold_closed = [p for p in closed if not (_TRUNCATED_HOLD_FLAGS & set(p.flags or ()))]
    excluded_truncated_positions = len(closed) - len(hold_closed)
    hold_times_sec: list[float] = []
    for p in hold_closed:
        if p.hold_duration_sec is not None and p.hold_duration_sec >= 0:
            hold_times_sec.append(float(p.hold_duration_sec))
        elif p.close_ts_ms is not None and p.open_ts_ms > 0 and p.close_ts_ms >= p.open_ts_ms:
            hold_times_sec.append((int(p.close_ts_ms) - int(p.open_ts_ms)) / 1000.0)

    median_hold_sec = float(np.median(hold_times_sec)) if hold_times_sec else None
    pct_hold_lt_60s = (
        sum(1 for h in hold_times_sec if h < 60.0) / len(hold_times_sec)
        if hold_times_sec
        else 0.0
    )

    # 2. Observed maker share & OHLCV coverage
    maker_share = _extract_maker_share(bundle, forensics or {})
    traded_syms = sorted({p.canonical_symbol for p in bundle.positions if p.canonical_symbol})
    if traded_syms:
        covered_syms = sum(
            1
            for s in traded_syms
            if (lookup_market_df(bundle.market_ohlcv, s) is not None and not lookup_market_df(bundle.market_ohlcv, s).empty)
        )
        market_coverage_pct = covered_syms / len(traded_syms)
    else:
        market_coverage_pct = 1.0 if bool(bundle.market_ohlcv) else 0.0

    no_ohlcv_data = (obs_d.get("verdict") == "NO_OHLCV_DATA") or (not bundle.market_ohlcv)
    orders_truncated = bool(meta.get("orders_truncated") or rec.get("orders_truncated"))

    # 3. Observed net fee / VIP rebate share
    net_pnl_usd = float(hl.get("net_pnl_usd", sum(float(p.net_pnl_quote) for p in closed)))
    all_in_net_pnl_usd = float(hl.get("all_in_net_pnl_usd", net_pnl_usd))

    pos_fee_vals = [float(getattr(p, "fees_usd", p.total_fees_quote) or 0.0) for p in closed]
    net_fee_usd = sum(pos_fee_vals)
    if abs(net_fee_usd) < 1e-12 and bundle.fills:
        net_fee_usd = sum(float(f.fee_usd if f.fee_usd != 0.0 else f.fee_quote) for f in bundle.fills)

    neg_fee_rebate_usd = (-net_fee_usd) if net_fee_usd < 0.0 else 0.0
    rebates_by_type = hl.get("rebates_by_type") or {}
    cf_rebate_usd = sum(
        float(v) for k, v in rebates_by_type.items() if str(k).upper() in REBATE_CASHFLOW_TYPES and float(v) > 0.0
    )
    if cf_rebate_usd == 0.0 and bundle.cashflows:
        cf_rebate_usd = sum(
            float(cf.amount_quote)
            for cf in bundle.cashflows
            if str(cf.event_type or "").upper() in REBATE_CASHFLOW_TYPES and float(cf.amount_quote) > 0.0
        )

    total_rebate_usd = neg_fee_rebate_usd + cf_rebate_usd
    pnl_denom = max(abs(all_in_net_pnl_usd), abs(net_pnl_usd), 1.0)
    computed_rebate_share = total_rebate_usd / pnl_denom
    meta_rebate_share = float(meta.get("rebate_share_of_pnl", 0.0) or 0.0)
    rebate_share = max(computed_rebate_share, meta_rebate_share)

    # 4. Upstream epistemic flags
    venue = str(bundle.venue or "").strip().lower()
    primary_arch = str(bot_d.get("primary_archetype") or "").strip().lower()
    obs_warnings = list(obs_d.get("warnings") or [])
    micro_gate_d = obs_d.get("microstructure_gate") or {}
    mm_scalper_trig = bool(micro_gate_d.get("mm_scalper_trigger") is True)
    obs_micro = bool(
        obs_d.get("microstructure_spread_capture_unreplicable") is True
        or "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" in obs_warnings
    )
    sub_bar_d = obs_d.get("sub_bar_blind_spot") or {}
    obs_sub_bar = bool(
        sub_bar_d.get("triggered") is True
        or obs_d.get("sub_bar_execution_blind_spot") is True
        or "SUB_BAR_EXECUTION_BLIND_SPOT" in obs_warnings
    )
    obs_coarse_bar = bool(
        sub_bar_d.get("coarse_bar_sub_bar_hold") is True
        or "COARSE_BAR_SUB_BAR_HOLD" in obs_warnings
    )
    is_coarse_bar_only = bool(
        obs_coarse_bar
        and pct_hold_lt_60s < 0.10
        and (median_hold_sec is None or median_hold_sec >= 90.0)
    )
    u_warnings = list(u_audit.get("warnings") or [])
    has_survivorship_warn = "EXPOST_UNIVERSE_SURVIVORSHIP_BIAS" in u_warnings
    requires_external_feed = (venue in EXTERNAL_FEED_VENUES) or bool(meta.get("requires_external_feed"))

    # 5. Evaluate explicit RED (institutional) and YELLOW (tick/data) barriers
    red_barriers: list[dict[str, Any]] = []
    yellow_barriers: list[dict[str, Any]] = []

    if (
        mm_scalper_trig
        or (obs_micro and (maker_share is None or maker_share >= 0.50))
        or (pct_hold_lt_60s >= 0.50 and maker_share is not None and maker_share >= 0.80)
    ):
        red_barriers.append(
            {
                "code": "L2_QUEUE_PRIORITY_MAKER_BARRIER",
                "severity": "CRITICAL",
                "metric_evidence": (
                    f"microstructure_spread_capture_unreplicable={obs_micro}, "
                    f"pct_hold_lt_60s={pct_hold_lt_60s:.1%}, "
                    f"maker_share={f'{maker_share:.1%}' if maker_share is not None else 'na'}"
                ),
                "free_data_option": (
                    "Free Binance Vision aggTrades + bookDepth (~0.5-1.5 GB/month) can inspect coarse trade flow, "
                    "but full L3 queue-position FIFO priority is not freely reconstructible."
                ),
                "infra_requirement": (
                    "Co-located low-latency market-making engine, live L2/L3 orderbook feed, queue-priority fill "
                    "simulator, and institutional/VIP maker fee tier."
                ),
                "user_action": (
                    "Stop coarse OHLCV replication. Confirm with the user whether to archive as non-replicable "
                    "institutional microstructure or supply dedicated L2 tick infrastructure."
                ),
            }
        )

    if rebate_share >= 0.15:
        red_barriers.append(
            {
                "code": "VIP_REBATE_DEPENDENCY_BARRIER",
                "severity": "CRITICAL",
                "metric_evidence": (
                    f"rebate_share_of_pnl={rebate_share:.1%} (>=15% threshold), "
                    f"net_fee_usd=${net_fee_usd:+,.2f}, cashflow_rebates_usd=${cf_rebate_usd:+,.2f}, "
                    f"net_pnl_usd=${net_pnl_usd:+,.2f}"
                ),
                "free_data_option": None,
                "infra_requirement": (
                    "Institutional VIP fee tier or protocol maker-rebate program (retail fee schedules turn positive "
                    "rebate-subsidized expectancy negative)."
                ),
                "user_action": (
                    "Pause and inform the user that >=15% of observed PnL depends on fee rebates/VIP subsidies "
                    "unavailable to retail accounts."
                ),
            }
        )

    if requires_external_feed:
        red_barriers.append(
            {
                "code": "EXTERNAL_FEED_BARRIER",
                "severity": "CRITICAL",
                "metric_evidence": (
                    f"venue={venue or 'unknown'}, requires_external_feed={bool(meta.get('requires_external_feed'))}, "
                    f"asset_classes={sorted({p.asset_class for p in bundle.positions})}"
                ),
                "free_data_option": "None (paid external sportsbook/event odds or proprietary off-venue feed not freely available).",
                "infra_requirement": (
                    "Paid real-time external odds/news/oracle pricing feed, cross-venue low-latency pricing model, "
                    "and event-resolution risk controls."
                ),
                "user_action": (
                    "Stop blind replication and ask the user whether they hold a licensed external pricing feed "
                    "for this venue/event domain."
                ),
            }
        )

    if is_coarse_bar_only:
        bar_sec_v = sub_bar_d.get("bar_interval_sec")
        sub_share_v = sub_bar_d.get("sub_bar_hold_share")
        yellow_barriers.append(
            {
                "code": "COARSE_BAR_RESOLUTION_MISMATCH",
                "severity": "WARNING",
                "metric_evidence": (
                    f"coarse_bar_sub_bar_hold=True, bar_interval_sec={bar_sec_v}s, "
                    f"sub_bar_hold_share={f'{float(sub_share_v):.1%}' if sub_share_v is not None else 'na'}, "
                    f"median_hold_sec={f'{median_hold_sec:.1f}s' if median_hold_sec is not None else 'na'}, "
                    f"pct_hold_lt_60s={pct_hold_lt_60s:.1%}"
                ),
                "free_data_option": (
                    "rea-quant fetch-market <ledger_dir> --tf 5m --context-tfs 1h,4h,1d --include-funding "
                    "--cutoff-utc <ISO> (or --tf 15m standard OHLCV bars; ~10-80 MB)"
                ),
                "infra_requirement": (
                    "Finer standard OHLCV bars (5m or 15m) matching observed multi-minute/hour holding horizons "
                    "(standard bar-level retail infrastructure, not L2/tick)."
                ),
                "user_action": (
                    "Pause and fetch finer 5m or 15m OHLCV bars via `rea-quant fetch-market --tf 5m` "
                    "(or `--tf 15m`) before replicating, rather than simulating on coarse 1h/4h bars."
                ),
            }
        )
    elif pct_hold_lt_60s >= 0.30 or (median_hold_sec is not None and median_hold_sec < 90.0) or obs_sub_bar or obs_micro:
        yellow_barriers.append(
            {
                "code": "SUB_MINUTE_LATENCY_BARRIER",
                "severity": "WARNING",
                "metric_evidence": (
                    f"pct_hold_lt_60s={pct_hold_lt_60s:.1%}, "
                    f"median_hold_sec={f'{median_hold_sec:.1f}s' if median_hold_sec is not None else 'na'}, "
                    f"sub_bar_execution_blind_spot={obs_sub_bar}, "
                    f"microstructure_spread_capture_unreplicable={obs_micro}"
                ),
                "free_data_option": (
                    "Free Binance Vision aggTrades + bookDepth (1s/tick synthesis, ~0.5-1.5 GB disk & ~3-10 min download)."
                ),
                "infra_requirement": (
                    "Sub-second execution latency, websocket tick/trade-tape ingestion, and tick-level slippage auditing."
                ),
                "user_action": (
                    "Pause before running 1m OHLCV replication and ask the user whether to download ~0.5-1.5 GB of "
                    "free tick/1s aggTrades data or stop due to sub-minute latency requirements."
                ),
            }
        )

    # Pre-era catastrophic tail-risk warning when --since / --era slicing is active (`RFC-BOTNESS-UI-TERMINAL-06`)
    pre_era = meta.get("pre_era_tail_risk") or {}
    era_sl = meta.get("era_slice") or {}
    since_active = (pre_era.get("since_ts_ms") is not None) or (era_sl.get("effective_since_ms") is not None)
    if since_active and bool(pre_era.get("triggered")):
        worst_r = pre_era.get("pre_era_worst_pos_return")
        full_mdd = pre_era.get("full_history_mtm_mdd")
        yellow_barriers.append(
            {
                "code": "HIDDEN_PRE_ERA_TAIL_RISK",
                "severity": "WARNING",
                "metric_evidence": (
                    f"since_ts_ms={pre_era.get('since_ts_ms')}, "
                    f"pre_era_closed_positions={pre_era.get('pre_era_closed_positions', 0)}, "
                    f"pre_era_worst_pos_return={f'{float(worst_r):.1%}' if worst_r is not None else 'na'}, "
                    f"full_history_mtm_mdd={f'{float(full_mdd):.1%}' if full_mdd is not None else 'na'}"
                ),
                "free_data_option": None,
                "infra_requirement": (
                    "Strict hard stop-loss, leverage cap, and full-history stress verification across pre-era crash regimes."
                ),
                "user_action": (
                    "Warn the user that `--since`/`--era` slicing hides severe pre-era tail losses "
                    "(worst pre-era trade <= -50% or full-history < until_ms MTM MDD <= -35%); inspect full history before sizing live capital."
                ),
            }
        )

    missing_data_reasons: list[str] = []
    if no_ohlcv_data:
        missing_data_reasons.append("NO_OHLCV_DATA")
    if traded_syms and market_coverage_pct < 0.50:
        missing_data_reasons.append(f"market_coverage_pct={market_coverage_pct:.1%}<50%")
    if has_survivorship_warn and primary_arch == "cross_sectional_stat_arb":
        missing_data_reasons.append("EXPOST_UNIVERSE_SURVIVORSHIP_BIAS(cross_sectional_stat_arb)")

    if missing_data_reasons:
        if has_survivorship_warn and primary_arch == "cross_sectional_stat_arb" and not no_ohlcv_data:
            free_opt = (
                "rea-quant fetch-market <ledger_dir> --universe-mode venue_top_liquid --universe-size 80 "
                "--cutoff-utc <ISO> (~50-200 MB)"
            )
            action = (
                "Pause cross-sectional replication and ask user to fetch a survivorship-free venue_top_liquid "
                "market universe before backtesting."
            )
        else:
            free_opt = (
                "rea-quant fetch-market <ledger_dir> --tf 1m --context-tfs 1h,4h,1d --include-funding "
                "--cutoff-utc <ISO> (~20-150 MB)"
            )
            action = (
                "Pause before guessing rules: fetch missing local OHLCV market data via `rea-quant fetch-market`, "
                "or ask the user to supply local market bars if venue download is blocked."
            )
        yellow_barriers.append(
            {
                "code": "MISSING_REQUIRED_DATA",
                "severity": "WARNING",
                "metric_evidence": "; ".join(missing_data_reasons),
                "free_data_option": free_opt,
                "infra_requirement": "Complete local OHLCV + funding/mark bars aligned strictly `< cutoff_utc`.",
                "user_action": action,
            }
        )

    # 6. Tier classification (strict precedence: BLACK -> RED -> YELLOW -> GREEN)
    is_discretionary_bot = (
        bot_d.get("verdict") == "DISCRETIONARY_NO_BOT_FINGERPRINT"
        and not no_ohlcv_data
        and not orders_truncated
    )
    is_pure_unobservable = (
        obs_d.get("verdict") == "UNOBSERVABLE_DO_NOT_AUTOMATE"
        and not no_ohlcv_data
        and not red_barriers
        and not yellow_barriers
    )

    all_barriers: list[dict[str, Any]] = []
    if is_discretionary_bot or is_pure_unobservable:
        tier = "REJECTED_DISCRETIONARY"
        traffic_light = "BLACK"
        requires_user_confirmation = True
        obs_is_observable = str(obs_d.get("verdict") or "") in ("OBSERVABLE", "OBSERVABLE_ENTRY_SUB_BAR_EXECUTION")
        if is_discretionary_bot and obs_is_observable:
            black_infra = (
                "Discretionary/non-programmatic execution fingerprint despite observable bar-level patterns; "
                "cannot be blindly cloned without human discretion."
            )
            recommended_next_action = (
                "STOP: Book shows discretionary/non-programmatic execution despite observable bar-level patterns; "
                "do not blindly automate without explicit human confirmation."
            )
        else:
            black_infra = "No systematic bar-level signal detected; cannot be mechanically automated."
            recommended_next_action = (
                "STOP: Book is discretionary or lacks observable causal signal; do not fabricate automated rules."
            )
        all_barriers.append(
            {
                "code": "DISCRETIONARY_OR_UNOBSERVABLE_STRATEGY",
                "severity": "CRITICAL",
                "metric_evidence": (
                    f"botness={bot_d.get('bot_score')}/100 ({bot_d.get('verdict')}), "
                    f"observability={obs_d.get('verdict')} (best_roc_auc={obs_d.get('best_roc_auc')})"
                ),
                "free_data_option": None,
                "infra_requirement": black_infra,
                "user_action": "Stop automation. Report observed discretionary/unobservable verdict honestly to the user.",
            }
        )
        all_barriers.extend(red_barriers)
        all_barriers.extend(yellow_barriers)
    elif red_barriers:
        tier = "HIGH_INSTITUTIONAL_BARRIER"
        traffic_light = "RED"
        requires_user_confirmation = True
        all_barriers = red_barriers + yellow_barriers
        codes_str = ", ".join(b["code"] for b in red_barriers)
        recommended_next_action = (
            f"STOP & EXPLAIN INSTITUTIONAL BARRIER ({codes_str}): Strategy depends on institutional L2/rebate/paid-feed "
            "infrastructure unavailable on retail OHLCV; do not blindly replicate or freeze."
        )
    elif yellow_barriers:
        tier = "MEDIUM_NEEDS_TICK_DATA"
        traffic_light = "YELLOW"
        requires_user_confirmation = True
        all_barriers = list(yellow_barriers)
        codes_str = ", ".join(b["code"] for b in yellow_barriers)
        if all(b["code"] == "COARSE_BAR_RESOLUTION_MISMATCH" for b in yellow_barriers):
            recommended_next_action = (
                f"PAUSE & ASK USER ({codes_str}): Fetch finer 5m or 15m standard OHLCV bars via "
                "`rea-quant fetch-market --tf 5m` before proceeding to replication."
            )
        else:
            recommended_next_action = (
                f"PAUSE & ASK USER ({codes_str}): Confirm required free market/tick data download (disk & time cost) "
                "or latency/tail-risk tolerance before proceeding to replication."
            )
    else:
        tier = "LOW_RETAIL_VIABLE"
        traffic_light = "GREEN"
        requires_user_confirmation = False
        all_barriers = []
        recommended_next_action = (
            "PROCEED: Retail-viable on bar-level OHLCV + funding; run `rea-quant replicate` and `diagnose-gap` on Dev."
        )

    return {
        "tier": tier,
        "traffic_light": traffic_light,
        "requires_user_confirmation": requires_user_confirmation,
        "barrier_codes": [b["code"] for b in all_barriers],
        "barriers": all_barriers,
        "recommended_next_action": recommended_next_action,
        "metrics_snapshot": {
            "closed_positions": len(closed),
            "excluded_truncated_positions": int(excluded_truncated_positions),
            "median_hold_sec": round(median_hold_sec, 2) if median_hold_sec is not None else None,
            "pct_hold_lt_60s": round(pct_hold_lt_60s, 4),
            "maker_share": round(maker_share, 4) if maker_share is not None else None,
            "market_coverage_pct": round(market_coverage_pct, 4),
            "no_ohlcv_data": no_ohlcv_data,
            "venue": venue,
            "net_fee_usd": round(net_fee_usd, 4),
            "total_rebate_usd": round(total_rebate_usd, 4),
            "rebate_share_of_pnl": round(rebate_share, 4),
            "microstructure_spread_capture_unreplicable": obs_micro,
            "sub_bar_execution_blind_spot": obs_sub_bar,
            "survivorship_warning": has_survivorship_warn,
        },
    }
