"""Layered STRATEGY.md v1 writer (L0 Card -> L1 Map -> L2 Domain Docs -> Sharded Trades -> L3 Dossiers -> L4 JSON)."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from rea_quant import __format_version__, __version__
from rea_quant.schema import CanonicalPosition, LedgerBundle

TRADE_SHARD_SIZE = 200


def estimate_tokens(text: str) -> int:
    """Zero-dependency token heuristic matching videomd (ASCII/4 + non-ASCII*0.75)."""
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_n
    return max(1, int(round(ascii_n / 4.0 + non_ascii * 0.75)))


def _iso_utc(ts_ms: int | None) -> str:
    if not ts_ms:
        return "OPEN"
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ym_utc(ts_ms: int | None) -> str:
    if not ts_ms:
        return "OPEN"
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m")


def _fmt_unit(val: Any, unit: str) -> str:
    """Format an optional numeric metric with a unit suffix without ever emitting `Nones`/`None%`/`Nonex`."""
    return f"{val}{unit}" if val is not None else "na"


def _to_native(obj: Any) -> Any:
    """Recursively coerce numpy scalars into native Python primitives for safe YAML serialization."""
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            return str(obj)
    return obj


def _dump_frontmatter(meta: dict[str, Any], body: str) -> str:
    fm = yaml.safe_dump(_to_native(meta), sort_keys=False, allow_unicode=True).strip()
    return f"---\n{fm}\n---\n\n{body.strip()}\n"


def _write_part(path: Path, part: str, body: str, extra_meta: dict[str, Any] | None = None) -> int:
    meta: dict[str, Any] = {"strategymd": __format_version__, "part": part}
    if extra_meta:
        meta.update(extra_meta)
    meta["tokens"] = estimate_tokens(body) + 45
    full = _dump_frontmatter(meta, body)
    meta["tokens"] = estimate_tokens(full)
    full = _dump_frontmatter(meta, body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(full, encoding="utf-8")
    return int(meta["tokens"])


def _select_dossier_positions(positions: list[CanonicalPosition], max_count: int = 12) -> list[tuple[int, CanonicalPosition]]:
    """Select the highest-value positions for L3 dossiers (worst losses, top wins, underwater winners, flagged)."""
    indexed = list(enumerate(positions, start=1))
    picked: dict[int, CanonicalPosition] = {}

    for i, p in sorted(indexed, key=lambda ip: ip[1].net_pnl_quote)[:4]:
        if p.net_pnl_quote < 0:
            picked[i] = p
    for i, p in sorted(indexed, key=lambda ip: ip[1].net_pnl_quote, reverse=True)[:4]:
        if p.net_pnl_quote > 0:
            picked[i] = p
    for i, p in indexed:
        if len(picked) >= max_count:
            break
        if p.flags:
            picked[i] = p
    for i, p in indexed[:3]:
        if len(picked) >= max_count:
            break
        picked.setdefault(i, p)

    return sorted(picked.items(), key=lambda x: x[0])[:max_count]


def _compact_reconciliation_dict(rec: dict[str, Any]) -> dict[str, Any]:
    """Strip unbounded `residuals` list before embedding reconciliation summary in Markdown."""
    compact = {k: v for k, v in rec.items() if k != "residuals"}
    if "residuals" in rec and "residuals_count" not in compact:
        compact["residuals_count"] = len(rec.get("residuals") or [])
    return compact


def write_strategy_package(
    out_dir: str | Path,
    bundle: LedgerBundle,
    analysis: dict[str, Any],
) -> Path:
    """Write complete STRATEGY.md + strategy/*.md (+ sharded trades for >200 pos) + L4 JSON artifacts."""
    root = Path(out_dir)
    sdir = root / "strategy"
    pdir = sdir / "positions"
    pdir.mkdir(parents=True, exist_ok=True)

    forensics = analysis["forensics"]
    markout = analysis["markout"]
    decomp = analysis["decomposition"]
    botness = analysis["botness"]
    obs = analysis["observability"]
    entry_rev = analysis["entry_reverse"]
    exit_rev = analysis["exit_reverse"]
    dsr = analysis["dsr"]
    hl = forensics["headline"]
    rec = forensics["reconciliation"]
    plat = forensics.get("platform_summary") or {}

    # Collect unresolved gaps honestly (REA epistemic discipline!)
    unresolved: list[str] = []
    if rec.get("orders_truncated"):
        unresolved.append(
            f"Order pagination was truncated ({rec.get('total_orders')}/{rec.get('orders_expected_total')} orders fetched); re-fetch with backoff."
        )
    if rec.get("uncovered_positions", 0) > 0:
        unresolved.append(
            f"{rec['uncovered_positions']}/{hl['total_positions']} positions lack order-level fills (aggregate position history only)."
        )
    if rec.get("residuals"):
        unresolved.append(
            f"{len(rec['residuals'])} position(s) have partial order-to-position quantity residuals."
        )
    if rec.get("mid_position_truncated_books", 0) > 0:
        unresolved.append(
            f"{rec['mid_position_truncated_books']} book(s) started mid-position (truncated ledger history); opening episode entry VWAP is unobserved."
        )
    if plat.get("positionShow") is False:
        unresolved.append("Platform hides live open positions (`positionShow: false`); unrealized floating drawdown on current open inventory is unobserved.")
    if forensics["execution_modes"]["passive_limit_share"] >= 0.4:
        unresolved.append("Canceled/unfilled resting orders and original submitted limit prices are unobserved in executed-fill exports.")
    if exit_rev.get("status") == "COMPLETED" and not exit_rev.get("exit_trigger_identified"):
        tol_s = (exit_rev.get("winner") or {}).get("joint_time_tol_sec", 60.0)
        unresolved.append(f"No tested exit rule reached >=25% joint (±{tol_s:.0f}s & ±1pp) holdout hit rate; exact parent exit clock/trigger remains unresolved.")
    if obs.get("verdict") in ("NO_OHLCV_DATA", "UNOBSERVABLE_DO_NOT_AUTOMATE"):
        unresolved.append(f"Entry observability ceiling verdict: {obs['verdict']} ({obs['reason']}).")
    sub_bar = obs.get("sub_bar_blind_spot") or {}
    if sub_bar.get("triggered"):
        unresolved.append(
            f"SUB_BAR_EXECUTION_BLIND_SPOT: {sub_bar.get('same_bar_roundtrip_share', 0.0):.1%} same-bar round-trips, "
            f"{sub_bar.get('sub_bar_hold_share', 0.0):.1%} sub-bar holds, median hold/bar="
            f"{_fmt_unit(sub_bar.get('median_hold_to_bar_ratio'), 'x')} on {_fmt_unit(sub_bar.get('bar_interval_sec'), 's')} bars "
            "without 1s coverage; intrabar entry/exit ordering is unobservable."
        )
    if sub_bar.get("coarse_bar_sub_bar_hold"):
        unresolved.append(
            f"COARSE_BAR_SUB_BAR_HOLD: {sub_bar.get('sub_bar_hold_share', 0.0):.1%} of holds are shorter than the coarse "
            f"{_fmt_unit(sub_bar.get('bar_interval_sec'), 's')} bar interval (median hold={_fmt_unit(sub_bar.get('median_hold_sec'), 's')}, "
            f"<60s share={sub_bar.get('pct_hold_lt_60s', 0.0):.1%}); fetch finer `15m`/`5m` bars via `rea-quant fetch-market --tf 5m` "
            "(coarse-bar resolution mismatch, not an L2 microstructure barrier)."
        )
    if obs.get("microstructure_spread_capture_unreplicable"):
        mm_g = obs.get("microstructure_gate") or {}
        unresolved.append(
            "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE: "
            + ("; ".join(mm_g.get("reasons") or []) or "sub-bar/L2 maker spread-capture strategy")
            + " — coarse OHLCV fee/fill replication is structurally invalid without L2 orderbook/1s tape."
        )
    u_audit = analysis.get("universe_audit") or {}
    if "EXPOST_UNIVERSE_SURVIVORSHIP_BIAS" in (u_audit.get("warnings") or []):
        unresolved.append(
            f"EXPOST_UNIVERSE_SURVIVORSHIP_BIAS: market universe ({u_audit.get('market_symbols_count')} symbols) is restricted to "
            f"ledger-traded symbols ({u_audit.get('ledger_symbols_count')}) without `venue_top_liquid` manifest; re-fetch with `--universe-mode venue_top_liquid` before cross-sectional replication."
        )
    era_sl = analysis.get("era_slice") or {}
    if era_sl.get("underpowered_post_break_slice"):
        unresolved.append(
            f"UNDERPOWERED_POST_BREAK_SLICE: post-changepoint slice has only {era_sl.get('post_break_positions', 0)} (<40) positions; automatic rule synthesis disabled."
        )
    if not bundle.market_ohlcv:
        unresolved.append("No local OHLCV market data supplied; MAE/MFE, markouts, and entry/exit tournaments require market bars.")
    unresolved.append("Off-venue/cross-exchange spot or option hedges are unobservable from a single-venue ledger.")

    analysis["unresolved"] = unresolved

    # --- L4 Machine Artifacts ---
    (root / "forensics.json").write_text(
        json.dumps(analysis, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (root / "strategy_spec.json").write_text(
        json.dumps(exit_rev["dual_spec"], indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    # --- L2: strategy/forensics.md ---
    clk = forensics["clock_regularity"]
    lad = forensics["ladder_and_ticks"]
    sz = forensics["sizing_law"]
    twap = forensics["exit_slicing"]
    sib = forensics["sibling_sync"]
    conc = forensics["concurrency_and_exposure"]
    waves = forensics.get("portfolio_waves") or {}
    mm = forensics["mae_mfe"]
    compact_rec = _compact_reconciliation_dict(rec)

    f_lines = [
        "# Execution Forensics (Observed Measurements)",
        "",
        "## Headline Ledger Metrics",
        f"- **Positions**: {hl['total_positions']} total ({hl['closed_positions']} closed, {hl.get('partially_closed_positions', 0)} partial) | **Fills**: {hl['total_fills']} ({hl.get('logical_orders_count', 0)} logical orders) | **Symbols**: {hl['unique_symbols']}",
        f"- **Direction Mix**: {hl['long_count']} LONG / {hl['short_count']} SHORT | **Trading Net PnL**: `${hl['net_pnl_usd']:,.2f}` | **Win Rate**: `{hl['win_rate']:.2%}` | **PF**: `{hl['profit_factor']}`",
        f"- **Daily Sharpe (ann., calendar-day)**: `{hl['daily_sharpe_ann']}` ({hl.get('active_trading_days', 0)} active / {hl.get('calendar_days', 0)} calendar days) | **Realized MaxDD**: `{hl['max_drawdown_pct']}%` | **Carry Share**: `{hl['carry_pnl_share']:.1%}`",
        f"- **Hold Time**: median `{_fmt_unit(hl['median_hold_sec'], 's')}`, p90 `{_fmt_unit(hl['p90_hold_sec'], 's')}` (wins `{_fmt_unit(hl['win_median_hold_sec'], 's')}` vs losses `{_fmt_unit(hl['loss_median_hold_sec'], 's')}`)",
        f"- **PnL Concentration**: Top-1 `{hl['top1_pnl_share']}`, Top-2 `{hl['top2_pnl_share']}`, PnL ex-Top-2 `${hl['pnl_ex_top2_usd']:,.2f}`",
    ]
    if hl.get("rebates_and_yield_usd") or hl.get("partially_closed_pnl_usd"):
        f_lines.append(
            f"- **Protocol Income & Partials**: rebates/yield `${hl.get('rebates_and_yield_usd', 0.0):+,.2f}` (`{json.dumps(hl.get('rebates_by_type') or {})}`), partial-closed realized `${hl.get('partially_closed_pnl_usd', 0.0):+,.2f}`, **All-In Net PnL** `${hl.get('all_in_net_pnl_usd', hl['net_pnl_usd']):+,.2f}`"
        )
    if plat:
        pwin = plat.get("performance_windows") or {}
        mdd_parts = [f"{k} MDD={v.get('mdd_pct')}%" for k, v in pwin.items() if v.get("mdd_pct") is not None]
        f_lines.append(
            f"- **Platform Provenance & Drawdown Honesty**: tags=`{plat.get('tags')}`, `positionShow={plat.get('positionShow')}`, windows=`{', '.join(mdd_parts) or 'na'}`"
        )
    if forensics.get("implied_cost_forensics"):
        icf = forensics["implied_cost_forensics"]
        f_lines.append(
            f"- **Position-Only Implied Cost Forensics**: `{icf['implied_execution_role']}` (median RT fee `{icf['implied_fee_rt_bps_median']} bps`, implied funding `${icf['implied_funding_usd']:+,.2f}`, matched `{icf['matched_positions']}`)"
        )

    f_lines.extend(
        [
            "",
            "## Bot-ness Gate & Structural Fingerprints",
            f"- **Bot-ness Score**: `{botness['bot_score']} / 100` (`{botness.get('scoring_mode', 'FULL_ORDER_TAPE')}`) → **`{botness['verdict']}`**",
            f"- **Breakdown**: `{json.dumps(botness['evidence_breakdown'])}`",
            f"- **Reconciliation Summary**: `{json.dumps(compact_rec)}`",
        ]
    )
    if rec.get("residuals"):
        for r in rec["residuals"][:5]:
            f_lines.append(
                f"  - Residual `{r['symbol']}`: entry_gap=`{r.get('entry_gap')}`, exit_gap=`{r.get('exit_gap')}`, ord_e=`{r.get('entry_qty_orders')}`, ord_x=`{r.get('exit_qty_orders')}`"
            )
    f_lines.extend(
        [
            f"- **Clock Regularity**: boundary=`{clk['strongest_period']}` (hit `{clk['boundary_hit_rate']:.1%}`, lift `{clk['boundary_lift']}x`), rayleigh=`{clk.get('rayleigh_best_period')}` (R=`{clk.get('rayleigh_R')}`, p=`{clk.get('rayleigh_p')}`, phase_hr=`{clk.get('dominant_utc_phase_hour')}`), close_1h_rate=`{clk.get('close_hourly_post_boundary_rate', 0.0):.1%}` ({clk.get('close_hourly_lift', 1.0)}x), REST_burst=`{clk.get('rest_api_burst_share', 0.0):.1%}`, tied_ms=`{clk['tied_order_ms_share']:.1%}`",
            f"- **Passive / Limit Mode**: passive share=`{forensics['execution_modes']['passive_limit_share']:.1%}`, median maker ratio=`{forensics['execution_modes']['median_maker_ratio']}`, fills/order=`{forensics['execution_modes'].get('median_fills_per_order')}`, orders/day=`{forensics['execution_modes'].get('logical_orders_per_day')}`, median limit lag=`{_fmt_unit(forensics['execution_modes']['median_limit_resting_lag_sec'], 's')}`",
            f"- **Price Lattice & Tick Front-Running**: multi-rung batches=`{lad['multi_rung_batches']}`, arithmetic exact=`{lad['arithmetic_exact']}`, arithmetic w/ gaps=`{lad['arithmetic_with_gaps']}`, geometric=`{lad['geometric_exact']}`, coarse_tick_walks=`{lad.get('coarse_tick_walks', 0)}`, conformity=`{lad['lattice_conformity_ratio']:.1%}`, 10-tick front-run=`{lad['front_run_10tick_hits']}/{lad['front_run_10tick_total']}` (`{lad['front_run_10tick_rate']:.1%}`)",
            f"- **Sizing Law**: `{sz['dominant_sizing_law']}` (basis=`{sz.get('sizing_basis')}`, median rung `${sz.get('median_rung_usd')}`, discrete coverage `{sz['discrete_tier_coverage']:.1%}`, eq_frac_cv `{sz.get('robust_equity_fraction_cv')}`, inv_vol_r `{sz.get('inverse_vol_corr')}`, ramp `{sz.get('progressive_ramp_law')}`)",
        ]
    )
    if sz.get("tiers"):
        f_lines.append("- **Detected Discrete Notional Tiers**: " + ", ".join(f"${t['tier_median_usd']} (n={t['count']})" for t in sz["tiers"][:6]))
    f_lines.extend(
        [
            f"- **Exit Slicing (TWAP)**: market close share=`{twap['market_close_share']:.1%}`, positions w/ ≥3 equal MARKET clips=`{twap['positions_with_3plus_equal_market_clips']}`, div-10 matches=`{twap['div10_twap_matches']}`, median adjacent clip gap=`{_fmt_unit(twap['median_adjacent_market_gap_sec'], 's')}`",
            f"- **Portfolio Waves & Concurrency**: peak concurrent=`{conc['peak_concurrent_positions']}`, peak gross=`${conc['peak_gross_exposure_usd']:,.2f}`, est peak lev=`{_fmt_unit(conc['peak_gross_leverage_est'], 'x')}`, simultaneous L/S=`{conc['simultaneous_long_short_rate']:.1%}`, multi-sym waves=`{waves.get('multi_symbol_wave_count', 0)}` (share `{waves.get('multi_symbol_wave_share', 0.0):.1%}`, within-wave CV `{waves.get('median_within_wave_notional_cv')}`), fixed-K mode=`{waves.get('fixed_k_mode')}` (purity `{waves.get('fixed_k_concurrency_purity', 0.0):.1%}`)",
        ]
    )
    if sib.get("available"):
        f_lines.append(
            f"- **Sibling Account Sync ({sib['sibling_name']})**: `{sib['matched_pairs']}` matched pairs (`{sib['same_millisecond_pairs']}` same-ms), matched PnL `${sib['matched_pnl_usd']:,.2f}` (`{sib['matched_pnl_share']}`), unmatched PnL `${sib['unmatched_pnl_usd']:,.2f}`, median notional ratio `{_fmt_unit(sib['median_notional_ratio'], 'x')}`, median entry diff `{_fmt_unit(sib['median_entry_cost_diff_bps'], ' bps')}`"
        )
    if markout["markout_table"]:
        f_lines.extend(
            [
                "",
                "## Post-Fill Markout Curve (Observed)",
                "| Horizon | Source | All Median % | All IQR % | Pos Rate | Still-Open Median % | Still-Open N |",
                "| ---: | :---: | ---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for r in markout["markout_table"]:
            f_lines.append(
                f"| +{r['horizon_sec']}s | {r['source']} | {r['all_median_pct']:+.3f}% | [{r['all_iqr_pct'][0]:+.2f}%, {r['all_iqr_pct'][1]:+.2f}%] | {r['all_positive_rate']:.1%} | {r['still_open_median_pct'] if r['still_open_median_pct'] is not None else '—'} | {r['still_open_n']} |"
            )
    if mm["top_underwater_winners"] or mm["worst_losses"]:
        f_lines.extend(["", "## Tail Stress & Underwater Winners (MAE)"])
        f_lines.append(f"- Enriched positions: `{mm['enriched_positions']}`, median MAE `{_fmt_unit(mm['median_mae_pct'], '%')}`, median MFE `{_fmt_unit(mm['median_mfe_pct'], '%')}`, max MAE `{_fmt_unit(mm['max_mae_pct'], '%')}`, underwater winners (>20% MAE): `{mm['underwater_winners_20pct_count']}`")
        for row in (mm["worst_losses"][:5] + mm["top_underwater_winners"][:5]):
            f_lines.append(
                f"  - `{row['symbol']}` {row['direction']} @ {_iso_utc(row['open_ts_ms'])}: MAE `{_fmt_unit(row['mae_pct'], '%')}`, est eq stress `{_fmt_unit(row['floating_loss_equity_pct'], '%')}`, net PnL `${row['net_pnl_usd']:,.2f}`"
            )
    tok_forensics = _write_part(sdir / "forensics.md", "forensics", "\n".join(f_lines))

    # --- L2: strategy/archetype.md ---
    a_lines = [
        "# Strategy Archetype~ & Sub-Sleeve Segmentation",
        "",
        f"- **Primary Archetype~**: `{botness['primary_archetype']}` (`{botness['primary_confidence']:.1%}`) · runner-up `{botness['runner_up_archetype']}`",
        f"- **Top Archetype Mix~**: `{json.dumps(botness['archetype_mix'])}`",
    ]
    if botness.get("portfolio_style"):
        a_lines.append(f"- **Portfolio Style~**: `{botness['portfolio_style']}`")
    if botness.get("auxiliary_sleeve"):
        a_lines.append(f"- **Auxiliary Sleeve~**: `{botness['auxiliary_sleeve']}`")
    reg = forensics.get("structural_regime_shift") or {}
    if reg.get("detected"):
        a_lines.append(
            f"- **Structural Regime Shift Detected**: split @ `{_iso_utc(reg.get('split_ts_ms'))}` (BIC gain `{reg.get('bic_gain')}`, R² `{reg.get('variance_explained')}` vs mid `{reg.get('midpoint_variance_explained')}`; early PnL `${reg.get('early_half_pnl_usd'):+,.2f}` vs late PnL `${reg.get('late_half_pnl_usd'):+,.2f}`; triggers: `{', '.join(reg.get('triggers') or [])}`)"
        )
    if era_sl and era_sl.get("applied"):
        a_lines.append(
            f"- **Era Slice Applied**: mode=`{era_sl.get('requested_era')}`, window=`{_iso_utc(era_sl.get('effective_since_ms'))}..{_iso_utc(era_sl.get('effective_until_ms'))}`, positions=`{era_sl.get('positions_after_slice')}/{era_sl.get('positions_before_slice')}`, warnings=`{era_sl.get('warnings') or []}`"
        )
    a_lines.extend(
        [
            "",
            "## Observed Sub-Sleeves",
            "| Sleeve | Positions | Wins | Losses | Win Rate | Net PnL (USD) | PnL Share | Symbols |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for sl in botness["sleeves"]:
        a_lines.append(
            f"| {sl['sleeve']} | {sl['positions']} | {sl['wins']} | {sl['losses']} | {sl['win_rate']:.1%} | ${sl['net_pnl_usd']:,.2f} | {sl['pnl_share']:.1%} | {sl['unique_symbols']} |"
        )
    tok_archetype = _write_part(sdir / "archetype.md", "archetype", "\n".join(a_lines))

    # --- L2: strategy/edge.md ---
    e_lines = [
        "# 4-Way Edge Decomposition & Kill-Switch Audit",
        "",
        f"- **Small-Sample Power Tier**: `{decomp['power_tier']}`",
        f"- **Entry Alpha~**: `{json.dumps(decomp['entry_alpha'])}`",
        f"- **Sizing Alpha~**: `{json.dumps(decomp['sizing_alpha'])}`",
        f"- **Beta & Carry Attribution**: `{json.dumps(decomp['beta_and_carry'])}`",
        "",
        "## Kill-Switch Red-Flag Diagnostics",
    ]
    if decomp["kill_switches"]:
        for ks in decomp["kill_switches"]:
            e_lines.append(f"- **`[{ks['severity']}] {ks['code']}`**: {ks['evidence']}")
    else:
        e_lines.append("- None triggered.")
    if decomp["exit_counterfactuals"]:
        e_lines.extend(
            [
                "",
                "## Counterfactual Stop-First Exit Replay (Actual vs. Mechanical)",
                "| Benchmark | N | Actual Mean % | Mechanical Mean % | Exit Alpha Δ% | Wilcoxon p | Mechanical Beats Actual? |",
                "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
            ]
        )
        for row in decomp["exit_counterfactuals"]:
            e_lines.append(
                f"| {row['benchmark']} | {row['n']} | {row['actual_mean_pct']:+.3f}% | {row['cf_mean_pct']:+.3f}% | {row['exit_alpha_vs_cf_pct']:+.3f}% | {row['wilcoxon_p']} | {'YES' if row['mechanical_beats_actual'] else 'NO'} |"
            )
    tok_edge = _write_part(sdir / "edge.md", "edge", "\n".join(e_lines))

    # --- L2: strategy/entry.md ---
    en_lines = [
        "# Entry Observability Ceiling & Hypothesis Tournament",
        "",
        f"- **Observability Verdict**: **`{obs['verdict']}`** — {obs['reason']}",
        f"- **Best Purged-CV Metrics**: effective ROC-AUC=`{obs.get('best_roc_auc')}`, PR-Lift=`{_fmt_unit(obs.get('best_pr_lift'), 'x')}`, Lift@5%=`{_fmt_unit(obs.get('best_lift_at_5pct'), 'x')}`, FDR hits=`{obs.get('total_fdr_features')}`",
    ]
    if obs.get("direction_sleeves"):
        en_lines.append(f"- **Direction Sleeves Gating**: `{json.dumps(obs['direction_sleeves'])}`")
    if obs.get("warnings"):
        en_lines.append(f"- **Observability Warnings**: `{', '.join(obs['warnings'])}`")
    if obs.get("excluded_low_coverage_features"):
        en_lines.append(
            f"- **Excluded Low-Coverage Features (<50% Dev)**: `{json.dumps(obs['excluded_low_coverage_features'])}`"
        )
    if u_audit and u_audit.get("warnings"):
        en_lines.append(f"- **Universe Survivorship Audit**: `{json.dumps(u_audit)}`")
    for d_key in ("long", "short"):
        d_res = obs.get(d_key) or {}
        if d_res.get("top_features"):
            po_note = f", price_only_AUC={d_res['price_only_roc_auc']}" if d_res.get("price_only_roc_auc") is not None else ""
            en_lines.extend(
                [
                    "",
                    f"## Top Causal Entry Features ({d_key.upper()}, n_pos={d_res.get('sample_pos')}{po_note})",
                    "| Feature | Cliff's δ | DCR (IQR ratio) | Entry Median | Flat Median | FDR q |",
                    "| --- | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for r in d_res["top_features"][:6]:
                dcr_str = f"{r['dcr_iqr_ratio']:.3f}" if r.get("dcr_iqr_ratio") is not None else "—"
                en_lines.append(
                    f"| {r['feature']} | {r['cliffs_delta']:+.3f} | {dcr_str} | {r['pos_median']} | {r['flat_median']} | {r.get('fdr_q', '—')} |"
                )
    if entry_rev.get("sparse_candidate_rules"):
        en_lines.extend(
            [
                "",
                "## Candidate Sparse Entry Rules~ (Dev Set, Laplace-Smoothed)",
                "| Direction | Rule~ | Dev TP / Total | Recall | Smooth Lift | Score |",
                "| :---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in entry_rev["sparse_candidate_rules"]:
            en_lines.append(
                f"| {r['direction']} | `{r['rule']}` | {r['dev_tp']}/{r['dev_pos_total']} | {r['dev_recall']:.1%} | {r['dev_lift']}x | {r['score']} |"
            )
    anc = entry_rev.get("passive_anchor_tournament") or {}
    if anc.get("applicable"):
        rest_s = f", resting>=60s median `{anc['resting_60s_median_near_offset_pct']}%`" if anc.get("resting_60s_median_near_offset_pct") is not None else ""
        en_lines.extend(
            [
                "",
                f"## Passive Ladder Price Anchor Tournament~ (N={anc['total_batches']}, causal median near offset `{anc['median_near_offset_pct']}%`{rest_s})",
                "| Model | Fitted Coef | Test N | Holdout Median Err (pp) | Holdout Mean Err (pp) | Within ±1pp |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in anc["models"]:
            en_lines.append(
                f"| {m['model']} | {m['fitted_coef']} | {m['test_n']} | {m['holdout_median_abs_err_pp']} | {m['holdout_mean_abs_err_pp']} | {m['within_1pp_hits']} |"
            )
    tok_entry = _write_part(sdir / "entry.md", "entry", "\n".join(en_lines))

    # --- L2: strategy/exit_risk.md ---
    ex_lines = [
        "# Exit Trigger Tournament, Risk Audit & Faithful vs. Hardened Specs",
        "",
        f"- **Exit Tournament Status**: `{exit_rev['status']}` (train={exit_rev['train_n']}, holdout={exit_rev['holdout_n']}, trigger_identified=`{exit_rev.get('exit_trigger_identified')}`)",
    ]
    if exit_rev.get("tournament"):
        tol_hdr = (exit_rev["tournament"][0].get("joint_time_tol_sec") or 60.0)
        ex_lines.extend(
            [
                "",
                "## Purged Holdout Exit Tournament~",
                f"| Rule | Calibrated Params | Holdout Triggered | Joint ±{tol_hdr:.0f}s & ±1pp | Timing p50 (s) | Return Err p50 (pp) | Holdout Score |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in exit_rev["tournament"]:
            ex_lines.append(
                f"| {r['rule']} | `{r['calibrated_params']}` | {r['holdout_triggered']}/{r['holdout_evaluated']} | {r['holdout_joint_60s_1pp']} | {r['holdout_timing_err_p50_sec']} | {r['holdout_return_err_p50_pp']} | {r['holdout_score']} |"
            )
    ex_lines.extend(
        [
            "",
            "## Stop-Loss Basis Audit",
            f"- `{json.dumps(exit_rev['stop_loss_audit'])}`",
            "",
            "## Dual Strategy Specification: Faithful vs. Hardened",
            "```yaml",
            yaml.safe_dump(_to_native(exit_rev["dual_spec"]), sort_keys=False, allow_unicode=True).strip(),
            "```",
        ]
    )
    tok_exit = _write_part(sdir / "exit_risk.md", "exit_risk", "\n".join(ex_lines))

    # --- L2: strategy/replicate.md ---
    feas = analysis.get("feasibility") or {
        "tier": "LOW_RETAIL_VIABLE",
        "traffic_light": "GREEN",
        "requires_user_confirmation": False,
        "barrier_codes": [],
        "barriers": [],
        "recommended_next_action": "PROCEED: Retail-viable on standard bar-level OHLCV + funding.",
        "metrics_snapshot": {},
    }
    rep_lines = [
        "# Replication Readiness, Copy-Decay, HAC-DSR & Lockbox Protocol",
        "",
        "## Feasibility, Data Granularity & Infrastructure Barriers",
        f"- **Tier**: `{feas['tier']}` (`{feas['traffic_light']}`) | **Requires User Confirmation**: `{feas['requires_user_confirmation']}`",
        f"- **Recommended Next Action**: {feas['recommended_next_action']}",
        f"- **Metrics Snapshot**: `{json.dumps(feas.get('metrics_snapshot') or {})}`",
    ]
    if feas.get("barriers"):
        rep_lines.extend(
            [
                "",
                "| Barrier | Severity | Evidence | Free Data Option | Infrastructure Requirement | User Action |",
                "| --- | :---: | --- | --- | --- | --- |",
            ]
        )
        for br in feas["barriers"]:
            fopt = br.get("free_data_option") or "None"
            rep_lines.append(
                f"| `{br['code']}` | {br['severity']} | {br['metric_evidence']} | {fopt} | {br['infra_requirement']} | {br['user_action']} |"
            )
    rep_lines.extend(
        [
            "",
            "## Deflated Sharpe Ratio (IID + Lo 2002 HAC)",
            f"- `{json.dumps(dsr)}`",
            "",
            "## Execution-Lag Copy-Decay Curve (Matched-Subset Denominator)",
            "| Lag | Net PnL (USD) | Matched Base PnL | Retention | Evaluated N |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in markout.get("copy_decay", []):
        mb = row.get("matched_base_pnl_usd", row["net_pnl_usd"])
        rep_lines.append(
            f"| +{row['lag_sec']}s | ${row['net_pnl_usd']:,.2f} | ${mb:,.2f} | {row['retention']:.1%} | {row['evaluated_n']} |"
        )
    rep_lines.extend(
        [
            "",
            "## Next Lockbox Step",
            "- Freeze specification with SHA-256 before evaluating on a virgin blind window:",
            f"  `rea-quant lockbox freeze {root} --spec {root / 'strategy_spec.json'}`",
        ]
    )
    tok_rep = _write_part(sdir / "replicate.md", "replicate", "\n".join(rep_lines))

    # --- L2: Position Ledger — Single `strategy/trades.md` (<=200 pos) OR Sharded `campaigns.md` + `trades/01.md..NN.md` (>200 pos) ---
    trade_dsl_lines = []
    for idx, p in enumerate(bundle.positions, start=1):
        mae_s = f"{p.mae_pct:.2f}%" if p.mae_pct is not None else "na"
        mfe_s = f"{p.mfe_pct:.2f}%" if p.mfe_pct is not None else "na"
        flg = ",".join(p.flags) if p.flags else "none"
        trade_dsl_lines.append(
            f"#{idx:03d} {_iso_utc(p.open_ts_ms)}..{_iso_utc(p.close_ts_ms)} | sym {p.canonical_symbol} | dir {p.direction.lower()} | mode {p.entry_mode.lower()} | notional ${p.peak_notional_usd:,.0f} | pnl ${p.net_pnl_quote:+,.2f} ({p.return_pct_unlev*100:+.2f}%) | mfe {mfe_s} mae {mae_s} | archetype~ {botness['primary_archetype']} | flag {flg}"
        )

    sharded = len(bundle.positions) > TRADE_SHARD_SIZE
    tok_trades = 0
    tok_campaigns = 0
    shard_tokens: list[int] = []
    trades_shard_dir = sdir / "trades"

    if not sharded:
        if trades_shard_dir.exists():
            shutil.rmtree(trades_shard_dir)
        if (sdir / "campaigns.md").exists():
            (sdir / "campaigns.md").unlink()
        trades_body = "# Position Ledger (`strategymd-trades`)\n\n```strategymd-trades\n" + "\n".join(trade_dsl_lines) + "\n```"
        tok_trades = _write_part(
            sdir / "trades.md", "trades", trades_body, extra_meta={"positions": len(bundle.positions)}
        )
    else:
        if (sdir / "trades.md").exists():
            (sdir / "trades.md").unlink()
        if trades_shard_dir.exists():
            shutil.rmtree(trades_shard_dir)
        trades_shard_dir.mkdir(parents=True, exist_ok=True)

        shard_index_rows: list[str] = []
        for s_i, start in enumerate(range(0, len(trade_dsl_lines), TRADE_SHARD_SIZE), start=1):
            chunk = trade_dsl_lines[start : start + TRADE_SHARD_SIZE]
            end_num = start + len(chunk)
            shard_name = f"{s_i:02d}.md"
            shard_body = (
                f"# Position Ledger Shard `{s_i:02d}` (`#{start+1:03d}..#{end_num:03d}`)\n\n"
                "```strategymd-trades\n" + "\n".join(chunk) + "\n```"
            )
            st_tok = _write_part(
                trades_shard_dir / shard_name,
                "trades_shard",
                shard_body,
                extra_meta={"shard": s_i, "range": [start + 1, end_num], "positions": len(chunk)},
            )
            shard_tokens.append(st_tok)
            shard_index_rows.append(
                f"| `strategy/trades/{shard_name}` | #{start+1:03d}..#{end_num:03d} | {len(chunk)} | {st_tok} |"
            )

        # Build compact `strategy/campaigns.md` rollup (Month x PnL + Shard Index)
        by_month: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "wins": 0, "pnl": 0.0, "longs": 0})
        for p in bundle.positions:
            ym = _ym_utc(p.open_ts_ms)
            by_month[ym]["n"] += 1
            if p.net_pnl_quote > 0:
                by_month[ym]["wins"] += 1
            if p.direction == "LONG":
                by_month[ym]["longs"] += 1
            by_month[ym]["pnl"] += p.net_pnl_quote

        c_lines = [
            f"# Campaign Rollup & Sharded Trade Index ({len(bundle.positions)} Positions)",
            "",
            "## Monthly Activity Rollup",
            "| Month (UTC) | Positions | Long % | Win Rate | Net PnL (USD) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for ym in sorted(by_month.keys()):
            st = by_month[ym]
            c_lines.append(
                f"| {ym} | {st['n']} | {st['longs']/max(1,st['n']):.1%} | {st['wins']/max(1,st['n']):.1%} | ${st['pnl']:+,.2f} |"
            )
        c_lines.extend(
            [
                "",
                "## Sharded Trade Files (`strategy/trades/*.md`)",
                "| Shard | Range | Positions | Tokens |",
                "| --- | :---: | ---: | ---: |",
            ]
        )
        c_lines.extend(shard_index_rows)
        tok_campaigns = _write_part(
            sdir / "campaigns.md",
            "campaigns",
            "\n".join(c_lines),
            extra_meta={"positions": len(bundle.positions), "shards": len(shard_tokens)},
        )

    # --- L3: Flagged / Top / Worst Position Dossiers ---
    dossier_tokens: list[int] = []
    for idx, p in _select_dossier_positions(bundle.positions):
        pos_meta = {
            "position": idx,
            "symbol": p.canonical_symbol,
            "direction": p.direction,
            "window": [_iso_utc(p.open_ts_ms), _iso_utc(p.close_ts_ms)],
            "observed": {
                "entry_vwap": round(p.avg_entry_price, 8),
                "exit_vwap": round(p.avg_exit_price, 8) if p.avg_exit_price is not None else None,
                "peak_notional_usd": round(p.peak_notional_usd, 2),
                "net_pnl_usd": round(p.net_pnl_quote, 2),
                "return_pct_unlev": round(p.return_pct_unlev * 100.0, 4),
                "entry_orders": p.entry_order_count,
                "exit_orders": p.exit_order_count,
                "raw_fills": p.raw_fill_count,
                "entry_mode": p.entry_mode,
                "mae_pct": p.mae_pct,
                "mfe_pct": p.mfe_pct,
                "floating_loss_equity_pct": p.floating_loss_equity_pct,
            },
            "inferred": {
                "archetype": botness["primary_archetype"],
                "confidence": botness["primary_confidence"],
                "decided_by": "tools",
            },
            "flags": list(p.flags),
        }
        p_body_lines = [
            f"## Observed Execution (`#{idx:03d} {p.canonical_symbol} {p.direction}`)",
            f"- Open `{_iso_utc(p.open_ts_ms)}` → Close `{_iso_utc(p.close_ts_ms)}` (hold `{_fmt_unit(p.hold_duration_sec, 's')}`).",
            f"- Entry VWAP `{p.avg_entry_price}`, Exit VWAP `{p.avg_exit_price}`, Net PnL `${p.net_pnl_quote:+,.2f}`, MAE `{_fmt_unit(p.mae_pct, '%')}`, MFE `{_fmt_unit(p.mfe_pct, '%')}`.",
        ]
        if p.reconciled_fills:
            p_body_lines.append("")
            p_body_lines.append("### Order Tape (first 15 fills)")
            for f in p.reconciled_fills[:15]:
                lag_s = f"{f.placement_lag_sec:.2f}s" if f.placement_lag_sec is not None else "na"
                p_body_lines.append(
                    f"- `{_iso_utc(f.timestamp_ms)}` {f.side} {f.order_type} qty=`{f.qty}` px=`{f.price}` ntl=`${f.notional_quote:,.2f}` lag=`{lag_s}`"
                )
        p_body_lines.extend(
            [
                "",
                "## Inferred Mechanism & Basis",
                f"- Assigned to primary archetype~ `{botness['primary_archetype']}` ({botness['primary_confidence']:.1%}).",
                "",
                "## Open Questions",
                "- Unfilled/canceled rungs and off-venue hedge legs remain unobserved.",
            ]
        )
        tok = _write_part(pdir / f"{idx:03d}.md", "position", "\n".join(p_body_lines), extra_meta=pos_meta)
        dossier_tokens.append(tok)

    avg_pos_tok = int(round(sum(dossier_tokens) / max(1, len(dossier_tokens))))
    forensics_json_tok = estimate_tokens((root / "forensics.json").read_text(encoding="utf-8"))

    # --- L0 + L1: Root STRATEGY.md ---
    w0, w1 = bundle.window_ms
    readers = list(analysis.get("readers", ["tools"]))
    card_meta: dict[str, Any] = {
        "strategymd": __format_version__,
        "name": bundle.name,
        "description": (
            f"{hl['closed_positions']} closed positions across {hl['unique_symbols']} symbols "
            f"(Net PnL ${hl['net_pnl_usd']:,.2f}, Win Rate {hl['win_rate']:.1%}, Daily Sharpe {hl['daily_sharpe_ann']}). "
            f"Bot-ness {botness['bot_score']}/100 ({botness['verdict']}); "
            f"inferred primary archetype~: {botness['primary_archetype']} ({botness['primary_confidence']:.1%})."
        ),
        "subject": {
            "venue": bundle.venue,
            "account_id_masked": bundle.account_id[:6] + "..." + bundle.account_id[-4:] if len(bundle.account_id) > 12 else bundle.account_id,
            "source_sha256": bundle.source_sha256,
            "window": [_iso_utc(w0), _iso_utc(w1)],
            "attribution~": {"entity": None, "confidence": 0.0, "source": "unattributed"},
        },
        "positions": len(bundle.positions),
        "fills": len(bundle.fills),
        "metrics": {
            "net_pnl_usd": hl["net_pnl_usd"],
            "win_rate": hl["win_rate"],
            "profit_factor": hl["profit_factor"],
            "daily_sharpe_ann": hl["daily_sharpe_ann"],
            "max_drawdown_pct": hl["max_drawdown_pct"],
            "carry_pnl_share": hl["carry_pnl_share"],
        },
        "botness": {
            "score": botness["bot_score"],
            "verdict": botness["verdict"],
        },
        "observability": {
            "verdict": obs["verdict"],
            "best_roc_auc": obs.get("best_roc_auc"),
            "best_pr_lift": obs.get("best_pr_lift"),
        },
        "feasibility": {
            "tier": feas["tier"],
            "traffic_light": feas["traffic_light"],
            "requires_user_confirmation": bool(feas["requires_user_confirmation"]),
            "barrier_codes": list(feas.get("barrier_codes") or []),
        },
        "inferred": {
            "primary_archetype": botness["primary_archetype"],
            "runner_up_archetype": botness["runner_up_archetype"],
            "archetype_mix": botness["archetype_mix"],
            "confidence": botness["primary_confidence"],
            "readers": readers,
        },
        "open_questions": len(unresolved),
        "disclaimer": "Quantitative historical forensics for research/engineering only; not investment advice.",
        "generator": {"name": "rea-quant", "version": __version__},
    }

    body_lines = [
        f"# `{bundle.name}` — Quantitative Strategy Reverse-Engineering Card",
        "",
        "## Top-Line Verdict",
        f"- **Bot-ness Gate**: `{botness['bot_score']}/100` → **`{botness['verdict']}`**",
        f"- **Primary Archetype~**: **`{botness['primary_archetype']}`** (`{botness['primary_confidence']:.1%}`, runner-up `{botness['runner_up_archetype']}`)",
        f"- **Observability Ceiling**: **`{obs['verdict']}`** — {obs['reason']}",
        f"- **Feasibility & Barrier Gate**: **`{feas['tier']}`** (`{feas['traffic_light']}`, barriers=`{', '.join(feas.get('barrier_codes') or []) or 'None'}`) — {feas['recommended_next_action']}",
        f"- **Kill-Switches Triggered**: `{', '.join(k['code'] for k in decomp['kill_switches']) or 'None'}`",
        "",
        "## Explicitly Unresolved Gaps (Do Not Fabricate)",
    ]
    for gap in unresolved:
        body_lines.append(f"- {gap}")

    map_rows = [
        f"strategy/forensics.md | {tok_forensics} | Reconciliation, bot fingerprints, clock/waves/lattice/sizing/TWAP/sibling sync, markout & MAE",
        f"strategy/archetype.md | {tok_archetype} | Multi-family archetype~ probability mix, regime shifts & sub-sleeve attribution",
        f"strategy/edge.md | {tok_edge} | 4-way edge decomposition (Entry x Exit x Sizing x Beta/Carry) & Kill-Switches",
        f"strategy/entry.md | {tok_entry} | Causal Purged-CV observability ceiling, sparse entry rules~ & ladder anchor tournament",
        f"strategy/exit_risk.md | {tok_exit} | Purged holdout exit tournament (H1-H7), stop-loss audit & Faithful vs. Hardened specs",
        f"strategy/replicate.md | {tok_rep} | Matched-subset copy-decay latency curve, IID/HAC-DSR & SHA-256 lockbox instructions",
    ]
    if not sharded:
        map_rows.append(f"strategy/trades.md | {tok_trades} | Compact pipe-delimited position ledger ({len(bundle.positions)} lines)")
    else:
        avg_shard_tok = int(round(sum(shard_tokens) / max(1, len(shard_tokens))))
        map_rows.append(f"strategy/campaigns.md | {tok_campaigns} | Monthly campaign rollup & shard index ({len(bundle.positions)} positions)")
        map_rows.append(f"strategy/trades/*.md | {avg_shard_tok} | Sharded pipe-delimited position ledger ({len(shard_tokens)} shards, tokens per shard)")

    map_rows.extend(
        [
            f"strategy/positions/*.md | {avg_pos_tok} | Flagged/benchmark per-position dossiers ({len(dossier_tokens)} files, tokens per file)",
            f"forensics.json | {forensics_json_tok} | Full raw deterministic JSON · programs only (do not dump into LLM context)",
            "report.html | - | Self-contained offline interactive HTML dashboard for human inspection",
            "share-card.svg | - | 1200x675 shareable forensic summary card",
        ]
    )

    body_lines.extend(
        [
            "",
            "## Progressive-Disclosure Map (`strategymd-map`)",
            "```strategymd-map",
            *map_rows,
            "```",
        ]
    )

    strategy_md_path = root / "STRATEGY.md"
    strategy_md_path.write_text(_dump_frontmatter(card_meta, "\n".join(body_lines)), encoding="utf-8")
    return strategy_md_path


_FEASIBILITY_TIER_BY_LIGHT = {
    "GREEN": "LOW_RETAIL_VIABLE",
    "YELLOW": "MEDIUM_NEEDS_TICK_DATA",
    "RED": "HIGH_INSTITUTIONAL_BARRIER",
    "BLACK": "REJECTED_DISCRETIONARY",
}
_FEASIBILITY_LIGHT_BY_TIER = {v: k for k, v in _FEASIBILITY_TIER_BY_LIGHT.items()}


def write_text_spec_package(
    out_dir: str | Path,
    spec: dict[str, Any],
) -> Path:
    """Write a conformant `STRATEGY.md` + `strategy_spec.json` package for `source_mode: "text_spec"`."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    norm_spec = dict(spec)
    norm_spec["source_mode"] = "text_spec"

    feas_in = norm_spec.get("feasibility")
    if not isinstance(feas_in, dict) or not feas_in:
        raise ValueError(
            "strategy_spec.json must explicitly declare `feasibility` (`traffic_light` and/or `tier`); "
            "refusing to silently default to GREEN."
        )
    feas_in = dict(feas_in)
    tl = str(feas_in.get("traffic_light") or "").strip().upper()
    tier = str(feas_in.get("tier") or "").strip()
    if tl and tl not in _FEASIBILITY_TIER_BY_LIGHT:
        raise ValueError(
            f"Invalid feasibility.traffic_light={tl!r} (allowed: {sorted(_FEASIBILITY_TIER_BY_LIGHT)})"
        )
    if tier and tier not in _FEASIBILITY_LIGHT_BY_TIER:
        raise ValueError(
            f"Invalid feasibility.tier={tier!r} (allowed: {sorted(_FEASIBILITY_LIGHT_BY_TIER)})"
        )
    if tl and tier and _FEASIBILITY_TIER_BY_LIGHT[tl] != tier:
        raise ValueError(
            f"Inconsistent feasibility mapping: traffic_light={tl!r} requires tier={_FEASIBILITY_TIER_BY_LIGHT[tl]!r}, got {tier!r}"
        )
    if tl and not tier:
        tier = _FEASIBILITY_TIER_BY_LIGHT[tl]
    elif tier and not tl:
        tl = _FEASIBILITY_LIGHT_BY_TIER[tier]
    if not tl:
        raise ValueError(
            "strategy_spec.json must explicitly declare `feasibility.traffic_light` or `feasibility.tier`; "
            "refusing to silently default to GREEN."
        )
    barrier_codes = [str(c).strip() for c in (feas_in.get("barrier_codes") or []) if str(c).strip()]
    from rea_quant.reverse.stats_lockbox import TOOL_PRIMITIVE_GAP_CODES

    if tl == "RED" and barrier_codes and all(c in TOOL_PRIMITIVE_GAP_CODES for c in barrier_codes):
        raise ValueError(
            f"UNSUPPORTED_KERNEL_PRIMITIVE ({barrier_codes}) is a tool-primitive boundary, not RED/HIGH_INSTITUTIONAL_BARRIER. "
            "Classify as YELLOW (tool/data gap) or cite a genuine institutional barrier code."
        )
    if tl in ("GREEN", "YELLOW"):
        from rea_quant.reverse.kernels import validate_kernel_params

        for k_name, kp_val in (norm_spec.get("kernel_params") or {}).items():
            if isinstance(kp_val, dict):
                validate_kernel_params(str(k_name), kp_val)
    rationale = str(feas_in.get("rationale") or "").strip()
    req_confirm = bool(feas_in.get("requires_user_confirmation", tl != "GREEN"))
    feas_norm = {
        "tier": tier,
        "traffic_light": tl,
        "requires_user_confirmation": req_confirm,
        "barrier_codes": barrier_codes,
        "rationale": rationale,
    }
    norm_spec["feasibility"] = feas_norm

    if tl == "BLACK":
        norm_spec["archetype"] = "discretionary_or_unobservable"

    src = dict(norm_spec.get("source_meta") or {})
    name = str(norm_spec.get("name") or src.get("slug") or root.name).strip()
    norm_spec["name"] = name
    title = str(src.get("title") or name).strip()
    source_type = str(src.get("source_type") or "text").strip()
    arch = str(norm_spec.get("archetype") or "trend_momentum_breakout").strip()

    prov = dict(norm_spec.get("rule_provenance") or {})
    explicit_rules = list(prov.get("explicit_rules") or [])
    inferred_params = dict(prov.get("inferred_params~") or prov.get("inferred_params") or {})
    unresolved_gaps = list(prov.get("unresolved_gaps") or [])
    claimed = dict(norm_spec.get("claimed_performance") or {})

    spec_path = root / "strategy_spec.json"
    spec_text = json.dumps(_to_native(norm_spec), indent=2, ensure_ascii=False)
    spec_path.write_text(spec_text + "\n", encoding="utf-8")
    spec_tok = estimate_tokens(spec_text)

    resolved_k = norm_spec.get("kernel")
    if resolved_k is None and tl in ("GREEN", "YELLOW"):
        from rea_quant.reverse.replicate import resolve_kernel_name

        resolved_k = resolve_kernel_name(norm_spec, "auto")

    card_meta: dict[str, Any] = {
        "strategymd": __format_version__,
        "source_mode": "text_spec",
        "name": name,
        "description": str(norm_spec.get("description") or f"Text/Spec reverse-engineered strategy: {title} ({tl} / {tier})."),
        "source": {
            "title": title,
            "source_type": source_type,
            "author_or_channel": src.get("author_or_channel"),
            "url": src.get("url"),
            "source_file": src.get("source_file"),
        },
        "feasibility": {
            "tier": tier,
            "traffic_light": tl,
            "requires_user_confirmation": req_confirm,
            "barrier_codes": barrier_codes,
        },
        "inferred": {
            "primary_archetype": arch,
            "kernel": resolved_k,
            "timeframe": norm_spec.get("timeframe"),
            "universe_symbols": norm_spec.get("universe_symbols"),
            "readers": ["agent"],
        },
        "claimed_performance": claimed or None,
        "open_questions": len(unresolved_gaps),
        "disclaimer": "Quantitative research/engineering specification extracted from public text/video/paper; not investment advice.",
        "generator": {"name": "rea-quant", "version": __version__},
    }

    body_lines = [
        f"# `{name}` — Quantitative Strategy Specification (`source_mode: text_spec`)",
        "",
        "## Top-Line Verdict & Feasibility Gate",
        f"- **Source**: `{title}` ({source_type}" + (f" · {src['author_or_channel']}" if src.get("author_or_channel") else "") + ")",
        f"- **Feasibility Gate**: **`{tier}`** (`{tl}`, barriers=`{', '.join(barrier_codes) or 'None'}`)",
        f"- **Primary Archetype~**: **`{arch}`**",
    ]
    if rationale:
        body_lines.append(f"- **Gate Rationale**: {rationale}")

    body_lines.extend(["", "## Explicit Rules (From Source)"])
    if explicit_rules:
        for r in explicit_rules:
            body_lines.append(f"- {r}")
    else:
        body_lines.append("- None explicitly specified as deterministic formulas in source.")

    body_lines.extend(["", "## Inferred Parameters (`~` Filled Assumptions)"])
    if inferred_params:
        for k, v in inferred_params.items():
            key_s = k if str(k).endswith("~") else f"{k}~"
            body_lines.append(f"- **`{key_s}`**: `{v}`")
    else:
        body_lines.append("- None (no parameters inferred beyond explicit source specification).")

    body_lines.extend(["", "## Claimed Performance (Source Disclosure)"])
    if claimed:
        for k, v in claimed.items():
            body_lines.append(f"- **{k}**: `{v}`")
    else:
        body_lines.append("- Unclaimed / no quantitative backtest metrics disclosed in source.")

    body_lines.extend(["", "## Explicitly Unresolved Gaps (Do Not Fabricate)"])
    if unresolved_gaps:
        for g in unresolved_gaps:
            body_lines.append(f"- {g}")
    else:
        body_lines.append("- None recorded beyond standard real-world execution/slippage assumptions.")

    if tl in ("GREEN", "YELLOW"):
        dual_view = {
            k: norm_spec[k]
            for k in ("archetype", "timeframe", "universe_symbols", "kernel_params", "faithful_spec", "hardened_spec")
            if k in norm_spec
        }
        tf_norm = str(norm_spec.get("timeframe") or "").strip().lower()
        tf_flag = f" --exec-tf {tf_norm}" if tf_norm in {"1m", "5m", "15m", "1h", "4h", "1d"} else ""
        body_lines.extend(
            [
                "",
                "## Faithful vs. Hardened Dual Spec",
                "```yaml",
                yaml.safe_dump(_to_native(dual_view), sort_keys=False, allow_unicode=True).strip(),
                "```",
                "",
                "## Next Verification Steps (Causal Replicate -> Virgin Lockbox)",
                f"1. DEV Causal Replication: `rea-quant replicate {root} --market-dir <dev_mkt>{tf_flag} --eval-tag DEV -o {root / 'rep_dev'}`",
                f"2. Pre-Register Freeze: `rea-quant lockbox freeze {root} --spec {spec_path} --replication-report {root / 'rep_dev/replication_report.json'} --virgin-start-utc <ISO>`",
                f"3. One-Shot Virgin Eval: `rea-quant replicate {root} --market-dir <virgin_mkt>{tf_flag} --since <ISO> --eval-tag VIRGIN_LOCKBOX -o {root / 'rep_virgin'}`",
            ]
        )
    else:
        body_lines.extend(
            [
                "",
                "## Gate Verdict: STOP (Do Not Replicate or Freeze)",
                f"- Replication and Virgin Lockbox freezing are **blocked** by `{tier}` (`{tl}`): `{', '.join(barrier_codes) or tier}`.",
            ]
        )

    body_lines.extend(
        [
            "",
            "## Progressive-Disclosure Map (`strategymd-map`)",
            "```strategymd-map",
            f"strategy_spec.json | {spec_tok} | Frozen machine-readable strategy specification (`source_mode: text_spec`)",
            "```",
        ]
    )

    strategy_md_path = root / "STRATEGY.md"
    strategy_md_path.write_text(_dump_frontmatter(card_meta, "\n".join(body_lines)), encoding="utf-8")
    return strategy_md_path
