"""Unified Causal Multi-Kernel Strategy Replication Orchestrator (`rea-quant replicate`)."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import (
    _tf_to_ms,
    infer_bar_interval_sec,
    load_local_market_context,
    lookup_market_df,
    parse_timestamp_ms,
    resample_ohlcv_causal,
    validate_causal_universe,
)
from rea_quant.reverse.kernels import (
    compute_required_warmup_bars,
    validate_entry_filters,
    validate_kernel_params,
)
from rea_quant.reverse.kernels.asymmetric_cta import run_asymmetric_cta_kernel
from rea_quant.reverse.kernels.cross_sectional import run_cross_sectional_kernel
from rea_quant.reverse.kernels.passive_wick_ladder import run_passive_wick_ladder_kernel
from rea_quant.reverse.kernels.spread_and_carry import (
    run_funding_carry_kernel,
    run_pairs_spread_kernel,
)
from rea_quant.reverse.observability import select_dev_benchmarks
from rea_quant.reverse.stats_lockbox import (
    TOOL_PRIMITIVE_GAP_CODES,
    TrialLedger,
    compute_dual_bound_dsr,
    verify_lockbox_for_eval,
)


class ReplicationGovernanceError(ValueError):
    """Raised when a replication request violates anti-overfitting or Virgin Lockbox governance."""


_EVAL_TAG_WATERMARKS = {
    "DEV": "DEV",
    "SPENT_DIAGNOSTIC": "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS",
    "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS": "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS",
    "VIRGIN_LOCKBOX": "VIRGIN_LOCKBOX",
}


def resolve_kernel_name(spec: dict[str, Any], kernel_arg: str = "auto") -> str:
    """Resolve replication kernel name from explicit CLI choice or `strategy_spec.json['archetype']`."""
    k = (kernel_arg or "auto").strip().lower()
    if k in (
        "passive_wick_ladder",
        "cross_sectional_rotational",
        "asymmetric_cta",
        "pairs_spread",
        "funding_carry",
    ):
        return k
    if k != "auto":
        raise ReplicationGovernanceError(f"Unsupported kernel: {kernel_arg!r}")
    arch = str(spec.get("archetype") or "").strip().lower()
    if arch == "passive_wick_ladder":
        return "passive_wick_ladder"
    if arch == "cross_sectional_stat_arb":
        return "cross_sectional_rotational"
    if arch in ("pairs_spread", "pairs_trading", "pair_spread"):
        return "pairs_spread"
    if arch in ("funding_carry_arb", "funding_carry"):
        return "funding_carry"
    return "asymmetric_cta"


def resolve_replication_mode(
    spec: dict[str, Any],
    kernel: str,
    spec_variant: str = "hardened",
    mode_arg: str = "auto",
) -> str:
    """Resolve effective replication mode (`long_only` | `long_short_neutral` | `both`) from CLI or spec."""
    m = (mode_arg or "auto").strip().lower()
    if m in ("long_only", "long_short_neutral", "both"):
        return m
    if m != "auto":
        raise ReplicationGovernanceError(f"Unsupported --mode: {mode_arg!r}")

    variant_key = "hardened_spec" if spec_variant == "hardened" else "faithful_spec"
    v_spec = spec.get(variant_key) or {}
    kp = (spec.get("kernel_params") or {}).get(kernel) or {}
    explicit_spec_mode = str(kp.get("mode") or v_spec.get("mode") or spec.get("mode") or "").strip().lower()
    if explicit_spec_mode in ("long_only", "long_short_neutral", "both"):
        return explicit_spec_mode

    enabled_dirs = [str(d).upper() for d in (v_spec.get("enabled_directions") or kp.get("directions") or [])]
    if kernel == "cross_sectional_rotational":
        tks = kp.get("top_k_short")
        gst = kp.get("gross_short_target")
        if (tks is not None and int(tks) > 0) or (gst is not None and float(gst) > 0.0) or ("SHORT" in enabled_dirs):
            return "long_short_neutral"
        return "long_only"
    if "SHORT" in enabled_dirs:
        return "long_short_neutral"
    return "long_only"


def _build_benchmark_daily_returns(market_ohlcv: dict[str, pd.DataFrame]) -> pd.Series | None:
    bdf = lookup_market_df(market_ohlcv, "BTCUSDT")
    if bdf is None or len(bdf) < 10:
        b_syms = select_dev_benchmarks(market_ohlcv, benchmarks_spec="auto", max_benchmarks=1)
        if not b_syms:
            return None
        bdf = market_ohlcv[b_syms[0]]
    if bdf is None or len(bdf) < 10:
        return None
    day_str = pd.to_datetime(bdf["ts_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    daily_c = pd.Series(bdf["close"].to_numpy(dtype=float), index=day_str).groupby(level=0).last().sort_index()
    return daily_c.pct_change().dropna()


_VALID_EXEC_TFS = frozenset({"1m", "5m", "15m", "1h", "4h", "1d"})
_TEXT_SPEC_TIER_BY_LIGHT = {
    "GREEN": "LOW_RETAIL_VIABLE",
    "YELLOW": "MEDIUM_NEEDS_TICK_DATA",
    "RED": "HIGH_INSTITUTIONAL_BARRIER",
    "BLACK": "REJECTED_DISCRETIONARY",
}
_TEXT_SPEC_LIGHT_BY_TIER = {v: k for k, v in _TEXT_SPEC_TIER_BY_LIGHT.items()}


def _select_exec_ohlcv(
    ctx: dict[str, Any],
    exec_tf: str,
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    tf = (exec_tf or "auto").strip().lower()
    primary = ctx["ohlcv"]
    if tf == "auto" or not primary:
        return primary, []
    mtf = ctx.get("ohlcv_mtf") or {}
    if tf in mtf and mtf[tf]:
        return mtf[tf], []
    target_ms = _tf_to_ms(tf)
    out: dict[str, pd.DataFrame] = {}
    finer_than_source = False
    for sym, df in primary.items():
        if df is None or df.empty:
            continue
        src_ms = int(round(infer_bar_interval_sec(df) * 1000.0))
        if target_ms > src_ms:
            r = resample_ohlcv_causal(df, tf)
            if not r.empty:
                out[sym] = r
        else:
            if target_ms < src_ms:
                finer_than_source = True
            out[sym] = df
    warns = ["EXEC_TF_FINER_THAN_SOURCE_BARS"] if finer_than_source else []
    return out, warns


def _extract_kernel_params(
    spec: dict[str, Any],
    kernel: str,
    spec_variant: str,
) -> dict[str, Any]:
    variant_key = "hardened_spec" if spec_variant == "hardened" else "faithful_spec"
    v_spec = spec.get(variant_key) or {}
    kp_root = (spec.get("kernel_params") or {}).get(kernel) or {}
    validate_kernel_params(kernel, kp_root)
    params = dict(kp_root)

    if v_spec.get("enabled_directions"):
        params.setdefault("directions", list(v_spec["enabled_directions"]))
    if v_spec.get("price_stop_pct") is not None and kernel != "cross_sectional_rotational":
        params.setdefault("price_stop_pct", float(v_spec["price_stop_pct"]))
    if v_spec.get("per_position_equity_stop_pct") is not None:
        params.setdefault("equity_stop_pct", float(v_spec["per_position_equity_stop_pct"]))
    if v_spec.get("max_concurrent_positions") is not None:
        params.setdefault("max_concurrent_positions", int(v_spec["max_concurrent_positions"]))
    if v_spec.get("max_rungs_per_position") is not None:
        params.setdefault("max_rungs", int(v_spec["max_rungs_per_position"]))
    if v_spec.get("margin_per_rung_cap_pct_equity") is not None:
        params.setdefault("margin_per_rung_cap_pct_equity", float(v_spec["margin_per_rung_cap_pct_equity"]))

    # Wire causal cash/regime switch rule cleanly into all 3 kernels (`v0.3.1`)
    reg_rule = (
        params.get("cash_regime_rule")
        or params.get("regime_filter")
        or v_spec.get("cash_regime_rule")
        or v_spec.get("regime_filter")
        or spec.get("cash_regime_rule")
        or spec.get("regime_filter")
    )
    if reg_rule is not None:
        params["cash_regime_rule"] = str(reg_rule)

    # Hardened vs Faithful per-leg stop & vol-target/DD-throttle isolation for cross_sectional_rotational (`v0.3.2`)
    # Never leak single-asset v_spec["price_stop_pct"] into cross-sectional portfolio legs!
    if kernel == "cross_sectional_rotational":
        llm = params.get("long_leg_mode") or v_spec.get("long_leg_mode") or spec.get("long_leg_mode")
        if llm is not None:
            params["long_leg_mode"] = str(llm)
        fac = params.get("factor") or v_spec.get("factor") or spec.get("factor")
        if fac is not None:
            params["factor"] = str(fac)
        if "price_stop_pct" not in kp_root:
            params.pop("price_stop_pct", None)
        if "stop_loss_pct" not in kp_root:
            params.pop("stop_loss_pct", None)
        if v_spec.get("per_leg_stop_pct") is not None:
            params["per_leg_stop_pct"] = float(v_spec["per_leg_stop_pct"])
        if spec_variant == "hardened":
            if (
                params.get("per_leg_stop_pct") is None
                and params.get("stop_loss_pct") is None
                and params.get("price_stop_pct") is None
            ):
                params["per_leg_stop_pct"] = 15.0
            if "target_ann_vol_pct" in v_spec:
                params["target_ann_vol_pct"] = v_spec["target_ann_vol_pct"]
            elif "target_ann_vol_pct" not in kp_root:
                params["target_ann_vol_pct"] = 10.0
            if "dd_throttle_pct" in v_spec:
                params["dd_throttle_pct"] = v_spec["dd_throttle_pct"]
            elif "dd_throttle_pct" not in kp_root:
                params["dd_throttle_pct"] = 5.0
        else:
            if "per_leg_stop_pct" not in v_spec:
                params.pop("per_leg_stop_pct", None)
                params.pop("stop_loss_pct", None)
                params.pop("price_stop_pct", None)
            if "target_ann_vol_pct" not in v_spec:
                params.pop("target_ann_vol_pct", None)
                params.pop("vol_target_lookback_days", None)
            if "dd_throttle_pct" not in v_spec:
                params.pop("dd_throttle_pct", None)
                params.pop("dd_throttle_scale", None)

    # Read-only benchmark enforcement (`M-04`): pass full market_ohlcv to benchmark/regime helpers,
    # restrict order execution strictly to `tradable_symbols` for single/multi-asset CTA, wick-ladder, pairs & funding carry specs!
    if kernel in ("passive_wick_ladder", "asymmetric_cta", "pairs_spread", "funding_carry"):
        u_syms = (
            params.get("tradable_symbols")
            or params.get("universe_symbols")
            or v_spec.get("universe_symbols")
            or spec.get("universe_symbols")
        )
        if isinstance(u_syms, (list, tuple, set)) and len(u_syms) > 0:
            params["tradable_symbols"] = [str(s).strip().upper() for s in u_syms if str(s).strip()]

    # For `asymmetric_cta`, honor explicit variant stop overrides (`init_sl_pct`, and `price_stop_pct` on `text_spec`)
    if kernel == "asymmetric_cta":
        if "init_sl_pct" in v_spec:
            params["init_sl_pct"] = float(v_spec["init_sl_pct"]) if v_spec["init_sl_pct"] is not None else None
        elif str(spec.get("source_mode") or "ledger").strip().lower() == "text_spec" and "price_stop_pct" in v_spec:
            params["init_sl_pct"] = float(v_spec["price_stop_pct"]) if v_spec["price_stop_pct"] is not None else None

    # For `pairs_spread`, isolate faithful vs hardened z_stop / pair_stop_pct cleanly (honoring explicit null overrides!)
    if kernel == "pairs_spread":
        if "pair_stop_pct" in v_spec:
            params["pair_stop_pct"] = float(v_spec["pair_stop_pct"]) if v_spec["pair_stop_pct"] is not None else None
        elif spec_variant == "faithful" and "pair_stop_pct" not in kp_root:
            params["pair_stop_pct"] = None
        if "z_stop" in v_spec:
            params["z_stop"] = float(v_spec["z_stop"]) if v_spec["z_stop"] is not None else None
        elif spec_variant == "faithful" and "z_stop" not in kp_root:
            params["z_stop"] = None

    # Validate declarative causal entry filters (ZERO eval()!)
    raw_filters = params.get("entry_filters") if "entry_filters" in params else spec.get("entry_filters")
    if raw_filters:
        params["entry_filters"] = validate_entry_filters(raw_filters)
    else:
        params["entry_filters"] = []

    return params


def _append_trial_from_result(
    trial_ledger: TrialLedger,
    trial_name: str,
    kernel: str,
    eval_tag_watermark: str,
    res: dict[str, Any],
    extra: dict[str, Any] | None = None,
    rf_annual_pct: float = 4.0,
) -> None:
    daily_df = res["daily_mtm_df"]
    if not daily_df.empty and "is_warmup" in daily_df.columns:
        eff_df = daily_df[~daily_df["is_warmup"].astype(bool)]
    else:
        eff_df = daily_df
    rets = eff_df["daily_mtm_ret"].to_numpy(dtype=float) if not eff_df.empty else np.array([], dtype=float)
    T = len(rets)
    rf_daily = ((1.0 + float(rf_annual_pct) / 100.0) ** (1.0 / 365.0) - 1.0) if (1.0 + float(rf_annual_pct) / 100.0) > 0.0 else 0.0
    ex = rets - rf_daily
    sr_nat = float(np.mean(ex) / max(np.std(ex, ddof=1), 1e-12)) if T >= 2 and float(np.std(ex, ddof=1)) > 1e-12 else 0.0
    ret_dict = (
        dict(zip(eff_df["date_utc"].astype(str).to_list(), rets.tolist()))
        if not eff_df.empty
        else None
    )
    trial_ledger.append(
        trial_name=trial_name,
        rule_family=kernel,
        split=eval_tag_watermark.lower(),
        T=T,
        sr_native=sr_nat,
        extra=extra or {},
        daily_returns=ret_dict,
    )


def _render_replication_md(report: dict[str, Any]) -> str:
    hl = report["headline"]
    dsr = report["dsr"]
    wm = report.get("warmup") or {}
    lines = [
        f"# Replication Report (`{report['kernel']}`)",
        "",
        f"- **Eval Tag**: `{report['eval_tag']}` | **Mode**: `{report.get('mode', 'auto')}` | **Exec TF**: `{report.get('exec_tf', 'auto')}` | **Rf**: `{hl.get('rf_annual_pct', 4.0):.2f}%`",
        f"- **Timing**: `{report['timing']}` | **Spec SHA-256**: `{report['spec_sha256'][:16]}...`",
        f"- **Window**: `{report['window']['start_ts_ms']}..{report['window']['end_ts_ms']}` ({report['window']['calendar_days']} calendar / {report['window'].get('effective_eval_days', report['window']['calendar_days'])} effective days; warmup req={wm.get('required_warmup_bars', 0)} actual={wm.get('actual_pre_since_bars', 0)} bars)",
        "",
        "## Headline Performance (Cost-Adjusted EOD MTM, Post-Warmup)",
        f"- **ROI**: `{hl['roi_pct']:+.2f}%` | **CAGR**: `{hl.get('cagr_pct', 0.0):+.2f}%` | **Excess CAGR (vs Rf)**: `{hl.get('excess_cagr_pct', 0.0):+.2f}%` | **Ann Vol**: `{hl.get('ann_vol_pct', 0.0):.2f}%`",
        f"- **Sharpe (Excess)**: `{hl.get('sharpe_excess_ann', hl['sharpe_ann']):.3f}` | **Log-Excess Sharpe**: `{hl.get('sharpe_log_excess_ann', 0.0):.3f}` | **Raw Sharpe**: `{hl['sharpe_ann']:.3f}` | **Calmar (Excess)**: `{hl.get('calmar_excess', 0.0):.2f}`",
        f"- **Realized MDD**: `{hl['realized_mdd_pct']:.2f}%` | **Peak Intraday MDD**: `{hl['peak_intraday_mdd_pct']:.2f}%` | **Max Trade MAE**: `{hl['max_trade_mae_pct']:.2f}%`",
        f"- **Trades**: `{hl['trades_count']}` (`{hl.get('closed_roundtrips', hl['trades_count'])}` closed RT) | **Exposure**: `{hl.get('exposure_pct', 0.0):.1f}%` ({hl.get('active_days', 0)} active days) | **Win Rate**: `{hl['win_rate']:.1%}` | **Payoff**: `{hl['payoff_ratio']:.2f}x` | **HTAR**: `{hl['htar']:.2f}x`",
        f"- **PnL Attribution**: Price `{hl['gross_price_pnl_pct']:+.2f}%`, Fees `{hl['fee_drag_pct']:+.2f}%`, Funding `{hl['funding_pnl_pct']:+.2f}%`, Ex-Funding `{hl['pnl_ex_funding_pct']:+.2f}%`",
        f"- **Concentration & Turnover**: Top-3 Symbol Share `{hl['top3_symbol_pnl_share']:.1%}` | Annualized Turnover `{hl['annualized_turnover']:.1f}x`",
        "",
        "## Dual-Bound Lo(2002) HAC-DSR & HAC-MinTRL",
        f"- **Trials**: `N_raw = {dsr.get('n_raw')}`, `N_eff_corr = {dsr.get('n_eff_corr')}`",
        f"- **Conservative Bound (`N_raw`)**: `SR* = {dsr.get('sr_star_n_raw')}`, `DSR_con = {dsr.get('dsr_conservative_n_raw')}`, `MinTRL(HAC) = {dsr.get('min_trl_n_raw')}`",
        f"- **Correlated Bound (`N_eff_corr`)**: `SR* = {dsr.get('sr_star_n_eff_corr')}`, `DSR_con = {dsr.get('dsr_conservative_n_eff_corr')}`, `MinTRL(HAC) = {dsr.get('min_trl_n_eff_corr')}`",
        f"- **Underpowered Track Record**: `{dsr.get('underpowered_track_record')}`",
    ]
    if report.get("claimed_vs_replicated"):
        cvr = report["claimed_vs_replicated"]
        cl = cvr.get("claimed") or {}
        rp = cvr.get("replicated") or {}
        lines.extend(
            [
                "",
                "## Claimed (Source Text) vs. Replicated (Causal Next-Bar Strict)",
                "| Metric | Source Claimed | Replicated (Causal) |",
                "| --- | --- | --- |",
                f"| Window | `{cl.get('window', 'na')}` | `{rp.get('calendar_days', 'na')} calendar days` |",
                f"| ROI % | `{cl.get('roi_pct', 'na')}` | `{rp.get('roi_pct', 'na')}%` |",
                f"| CAGR % | `{cl.get('cagr_pct', 'na')}` | `{rp.get('cagr_pct', 'na')}%` |",
                f"| Sharpe (ann) | `{cl.get('sharpe', 'na')}` | `{rp.get('sharpe_ann', 'na')}` |",
                f"| Max Drawdown % | `{cl.get('mdd_pct', 'na')}` | `{rp.get('peak_intraday_mdd_pct', 'na')}% (intraday)` |",
                f"| Win Rate | `{cl.get('win_rate', 'na')}` | `{rp.get('win_rate', 'na')}` |",
                f"| Trades | `{cl.get('trades_count', 'na')}` | `{rp.get('trades_count', 'na')}` |",
                f"| Fee / Slippage Model | `{cl.get('fee_assumption', 'na')}` | `{rp.get('fee_model', 'na')}` |",
            ]
        )
        if cl.get("notes"):
            lines.append(f"- **Source Claim Notes**: {cl['notes']}")
    if report.get("warnings"):
        lines.extend(["", "## Warnings"])
        for w in report["warnings"]:
            lines.append(f"- `{w}`")
    if report.get("quarterly_stability"):
        lines.extend(
            [
                "",
                "## Quarterly Stability",
                "| Quarter | Days | ROI % | Sharpe (ann) | MDD % | Beta Bench |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for q in report["quarterly_stability"]:
            lines.append(
                f"| {q['quarter']} | {q['days']} | {q['roi_pct']:+.2f}% | {q['sharpe_ann']:.2f} | {q['mdd_pct']:.2f}% | {q['beta_bench']} |"
            )
    if report.get("ablations"):
        lines.extend(["", "## Dev-Only Component Ablations / Risk Audit", "```json", json.dumps(report["ablations"], indent=2), "```"])
    return "\n".join(lines) + "\n"


def run_replication(
    spec_or_pkg_dir: str | Path,
    market_dir: str | Path,
    out_dir: str | Path | None = None,
    ledger_dir: str | Path | None = None,
    kernel: str = "auto",
    spec_variant: str = "hardened",
    timing: str = "next_bar_strict",
    mode: str = "auto",
    exec_tf: str = "auto",
    since: str | int | None = None,
    until: str | int | None = None,
    universe_top_n: int | None = None,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    initial_equity: float = 10_000.0,
    rf_annual_pct: float = 4.0,
    allow_zero_cost_debug: bool = False,
    ablate_components: bool = False,
    risk_audit: bool = False,
    eval_tag: str = "DEV",
    trial_ledger_path: str | Path | None = None,
    enforce_manifest_cutoff: bool = True,
) -> dict[str, Any]:
    """Execute single frozen-spec causal replication across any of the 3 v0.3 kernels with strict governance."""
    raw_tag = (eval_tag or "DEV").strip().upper()
    if raw_tag not in _EVAL_TAG_WATERMARKS:
        raise ReplicationGovernanceError(f"Unsupported --eval-tag: {eval_tag!r}")
    watermark_tag = _EVAL_TAG_WATERMARKS[raw_tag]
    is_dev = watermark_tag == "DEV"
    is_virgin = watermark_tag == "VIRGIN_LOCKBOX"

    # Guard 1: Zero-cost rejection unless explicitly flagged for debug
    total_cost_bps = float(maker_fee_bps) + float(taker_fee_bps) + float(slippage_bps)
    if total_cost_bps <= 0.0 and not allow_zero_cost_debug:
        raise ReplicationGovernanceError(
            "Zero total transaction cost (maker + taker + slippage == 0) is rejected. "
            "Provide realistic fees/slippage or pass --allow-zero-cost-debug."
        )

    # Resolve spec file & optional package root
    sp_in = Path(spec_or_pkg_dir)
    if sp_in.is_dir():
        pkg_root = sp_in
        spec_path = sp_in / "strategy_spec.json"
    else:
        spec_path = sp_in
        pkg_root = sp_in.parent
    if not spec_path.exists():
        raise FileNotFoundError(f"Strategy specification not found: {spec_path}")

    spec_text = spec_path.read_text(encoding="utf-8")
    spec = json.loads(spec_text)
    spec_sha256 = hashlib.sha256(spec_text.encode("utf-8")).hexdigest()

    # Guard 1b: Spec/Text Mode 4-color feasibility gate (`RED` / `BLACK` / missing / inconsistent refused cleanly!)
    source_mode = str(spec.get("source_mode") or "ledger").strip().lower()
    if source_mode == "text_spec":
        feas = spec.get("feasibility")
        if not isinstance(feas, dict) or not feas:
            raise ReplicationGovernanceError(
                "Text-spec feasibility gate refused replication: missing `feasibility` block in strategy_spec.json."
            )
        tl = str(feas.get("traffic_light") or "").strip().upper()
        tier = str(feas.get("tier") or "").strip()
        if not tl and tier in _TEXT_SPEC_LIGHT_BY_TIER:
            tl = _TEXT_SPEC_LIGHT_BY_TIER[tier]
        if not tier and tl in _TEXT_SPEC_TIER_BY_LIGHT:
            tier = _TEXT_SPEC_TIER_BY_LIGHT[tl]
        if tl not in _TEXT_SPEC_TIER_BY_LIGHT or tier != _TEXT_SPEC_TIER_BY_LIGHT[tl]:
            raise ReplicationGovernanceError(
                f"Text-spec feasibility gate refused replication: invalid or mismatched feasibility "
                f"(traffic_light={tl!r}, tier={tier!r})."
            )
        if tl in ("RED", "BLACK") or tier in ("HIGH_INSTITUTIONAL_BARRIER", "REJECTED_DISCRETIONARY"):
            raw_bc = [str(x).strip() for x in (feas.get("barrier_codes") or []) if str(x).strip()]
            only_tool_gap = (tl == "RED" or tier == "HIGH_INSTITUTIONAL_BARRIER") and bool(raw_bc) and all(
                c in TOOL_PRIMITIVE_GAP_CODES for c in raw_bc
            )
            if not only_tool_gap:
                bcodes = ", ".join(raw_bc) or (tier or tl)
                rationale = str(feas.get("rationale") or "").strip()
                raise ReplicationGovernanceError(
                    f"Text-spec feasibility gate refused replication: tier={tier or tl} ({tl}), barriers=[{bcodes}]"
                    + (f" — {rationale}" if rationale else "")
                )

    resolved_kernel = resolve_kernel_name(spec, kernel)

    # Guard 2: `close_confirmed` forbidden on VIRGIN_LOCKBOX or non-passive_wick_ladder kernels
    if timing == "close_confirmed":
        if is_virgin:
            raise ReplicationGovernanceError(
                "`--timing close_confirmed` is strictly FORBIDDEN under `--eval-tag VIRGIN_LOCKBOX` (`next_bar_strict` required)."
            )
        if resolved_kernel != "passive_wick_ladder":
            raise ReplicationGovernanceError(
                f"`--timing close_confirmed` is only permitted on `passive_wick_ladder` in DEV, not `{resolved_kernel}`."
            )
    elif timing != "next_bar_strict":
        raise ReplicationGovernanceError(f"Unsupported timing mode: {timing!r}")

    # Guard 3: `--ablate-components` & `--risk-audit` strictly forbidden outside DEV
    if (ablate_components or risk_audit) and not is_dev:
        raise ReplicationGovernanceError(
            "`--ablate-components` and `--risk-audit` are strictly restricted to `--eval-tag DEV`."
        )

    # Guard 4: VIRGIN_LOCKBOX SHA-256 verification, frozen-spec canonical equality & universe_top_n / mode / exec_tf integrity
    lockbox_freeze_sha256: str | None = None
    frozen_mode_override: str | None = None
    frozen_exec_tf_override: str | None = None
    spec_top_n = spec.get("universe_top_n") or (
        ((spec.get("kernel_params") or {}).get(resolved_kernel) or {}).get("universe_top_n")
    )
    explicit_universe_top_n: int | None = (
        int(universe_top_n)
        if universe_top_n is not None
        else (int(spec_top_n) if spec_top_n is not None else None)
    )
    if is_virgin:
        try:
            lockbox_doc = verify_lockbox_for_eval(pkg_root)
        except Exception as exc:
            raise ReplicationGovernanceError(f"VIRGIN_LOCKBOX verification failed: {exc}") from exc
        frozen_spec = lockbox_doc.get("frozen_spec")
        if json.dumps(spec, sort_keys=True) != json.dumps(frozen_spec, sort_keys=True):
            raise ReplicationGovernanceError(
                "VIRGIN_LOCKBOX spec mismatch: strategy_spec.json differs from SHA-256 frozen lockbox_freeze.json!"
            )
        frozen_top_n = lockbox_doc.get("universe_top_n")
        if frozen_top_n is not None:
            if universe_top_n is None:
                explicit_universe_top_n = int(frozen_top_n)
            elif int(universe_top_n) != int(frozen_top_n):
                raise ReplicationGovernanceError(
                    f"VIRGIN_LOCKBOX universe_top_n mismatch: CLI requested {universe_top_n}, "
                    f"but SHA-256 frozen lockbox requires {int(frozen_top_n)}!"
                )
            else:
                explicit_universe_top_n = int(frozen_top_n)
        frozen_mode = lockbox_doc.get("mode")
        if frozen_mode is not None and str(frozen_mode).strip().lower() not in ("", "auto"):
            fm = str(frozen_mode).strip().lower()
            req_m = (mode or "auto").strip().lower()
            if req_m == "auto":
                frozen_mode_override = fm
            elif req_m != fm:
                raise ReplicationGovernanceError(
                    f"VIRGIN_LOCKBOX mode mismatch: CLI requested {req_m!r}, "
                    f"but SHA-256 frozen lockbox requires {fm!r}!"
                )
            else:
                frozen_mode_override = fm
        frozen_tf = lockbox_doc.get("exec_tf")
        if frozen_tf is not None and str(frozen_tf).strip().lower() not in ("", "auto"):
            ftf = str(frozen_tf).strip().lower()
            req_tf = (exec_tf or "auto").strip().lower()
            if req_tf == "auto":
                frozen_exec_tf_override = ftf
            elif req_tf != ftf:
                raise ReplicationGovernanceError(
                    f"VIRGIN_LOCKBOX exec_tf mismatch: CLI requested {req_tf!r}, "
                    f"but SHA-256 frozen lockbox requires {ftf!r}!"
                )
            else:
                frozen_exec_tf_override = ftf
        spec = frozen_spec
        resolved_kernel = resolve_kernel_name(spec, kernel)
        lockbox_freeze_sha256 = str(lockbox_doc.get("_verified_sha256") or "")
    eff_universe_top_n = (
        explicit_universe_top_n
        if resolved_kernel != "cross_sectional_rotational"
        else (explicit_universe_top_n if explicit_universe_top_n is not None else 80)
    )
    resolved_mode = (
        frozen_mode_override
        if frozen_mode_override is not None
        else resolve_replication_mode(spec, resolved_kernel, spec_variant=spec_variant, mode_arg=mode)
    )

    # Load market context (enforcing universe_manifest cutoff!)
    ctx = load_local_market_context(market_dir, enforce_manifest_cutoff=enforce_manifest_cutoff)
    eff_exec_tf = frozen_exec_tf_override if frozen_exec_tf_override is not None else (exec_tf or "auto").strip().lower()
    if eff_exec_tf == "auto" and source_mode == "text_spec":
        spec_tf = str(spec.get("timeframe") or "").strip().lower()
        if spec_tf in _VALID_EXEC_TFS:
            eff_exec_tf = spec_tf
    exec_ohlcv, tf_warnings = _select_exec_ohlcv(ctx, eff_exec_tf)
    if not exec_ohlcv:
        raise ValueError(f"No OHLCV market series loaded from {market_dir}")

    since_ms = parse_timestamp_ms(since)
    until_ms = parse_timestamp_ms(until)
    funding_ctx = ctx.get("funding") or {}
    mtf_ctx = ctx.get("ohlcv_mtf") or {}

    # Strictly truncate exec_ohlcv, funding & MTF < until_ms BEFORE benchmark selection & kernels (`VETO-04`)
    if until_ms is not None:
        trunc_exec: dict[str, pd.DataFrame] = {}
        for sym, df in exec_ohlcv.items():
            if df is not None and not df.empty and "ts_ms" in df.columns:
                if df.attrs.get("series_type") == "probability_curve" or len(df) < 2:
                    sub = df[df["ts_ms"] < until_ms].reset_index(drop=True)
                else:
                    bar_ms = max(1_000, int(round(infer_bar_interval_sec(df) * 1000.0)))
                    sub = df[(df["ts_ms"] < until_ms) & ((df["ts_ms"] + bar_ms - 1) <= until_ms)].reset_index(drop=True)
                if not sub.empty:
                    sub.attrs.update(df.attrs)
                    trunc_exec[sym] = sub
        exec_ohlcv = trunc_exec
        if not exec_ohlcv:
            raise ValueError(f"No OHLCV market series available prior to until_ms={until_ms}")
        funding_ctx = {
            sym: fdf[fdf["funding_time_ms"] < until_ms].reset_index(drop=True)
            for sym, fdf in funding_ctx.items()
            if fdf is not None and not fdf.empty
        }
        trunc_mtf: dict[str, dict[str, pd.DataFrame]] = {}
        for tf_k, tf_map in mtf_ctx.items():
            tf_ms = _tf_to_ms(tf_k)
            trunc_mtf[tf_k] = {}
            for sym, df in tf_map.items():
                if df is not None and not df.empty and "ts_ms" in df.columns:
                    sub = df[(df["ts_ms"] < until_ms) & ((df["ts_ms"] + tf_ms) <= until_ms)].reset_index(drop=True)
                    if not sub.empty:
                        sub.attrs.update(df.attrs)
                        trunc_mtf[tf_k][sym] = sub
        mtf_ctx = trunc_mtf

    bench_daily_rets = _build_benchmark_daily_returns(exec_ohlcv)
    params = _extract_kernel_params(spec, resolved_kernel, spec_variant)

    extra_warnings: list[str] = list(tf_warnings)
    if total_cost_bps <= 0.0 and allow_zero_cost_debug:
        extra_warnings.append("ZERO_COST_DEBUG_MODE")

    # Deterministic Warmup Pre-Roll Verification & Isolation (`v0.7.0`)
    trad_syms_upper = (
        {str(s).strip().upper() for s in (params.get("tradable_symbols") or []) if str(s).strip()}
        if params.get("tradable_symbols")
        else None
    )
    if resolved_kernel == "pairs_spread" and params.get("leg_a") and params.get("leg_b"):
        trad_syms_upper = {str(params["leg_a"]).strip().upper(), str(params["leg_b"]).strip().upper()}
    active_dfs = [
        df
        for sym, df in exec_ohlcv.items()
        if df is not None and not df.empty and (trad_syms_upper is None or sym.upper() in trad_syms_upper)
    ]
    if not active_dfs:
        active_dfs = [df for df in exec_ohlcv.values() if df is not None and not df.empty]
    bar_secs = [infer_bar_interval_sec(df) for df in active_dfs]
    modal_bar_sec = float(Counter(int(round(x)) for x in bar_secs).most_common(1)[0][0]) if bar_secs else 3600.0
    bar_ms_modal = max(1_000, int(round(modal_bar_sec * 1000.0)))

    warmup_spec = dict(spec)
    kp_warm = dict(spec.get("kernel_params") or {})
    kp_warm[resolved_kernel] = dict(params)
    warmup_spec["kernel_params"] = kp_warm
    required_warmup_bars = compute_required_warmup_bars(warmup_spec, resolved_kernel, modal_bar_sec)

    if since_ms is not None and active_dfs:
        pre_counts = [int((df["ts_ms"] < since_ms).sum()) for df in active_dfs]
        actual_pre_since_bars = int(min(pre_counts)) if resolved_kernel == "pairs_spread" else int(round(float(np.median(pre_counts))))
        if actual_pre_since_bars < required_warmup_bars and "WARMUP_EATS_EVAL_WINDOW" not in extra_warnings:
            extra_warnings.append("WARMUP_EATS_EVAL_WINDOW")
    else:
        actual_pre_since_bars = 0

    warmup_deficit_bars = max(0, required_warmup_bars - actual_pre_since_bars)
    eval_start_cands: list[int] = []
    for df in active_dfs:
        ts_vals = df["ts_ms"].to_numpy(dtype=np.int64)
        in_win = ts_vals[ts_vals >= since_ms] if since_ms is not None else ts_vals
        if len(in_win) > 0:
            eval_start_cands.append(int(in_win.min()))
    eval_start_ts_ms = min(eval_start_cands) if eval_start_cands else None
    warmup_end_ts_ms = (
        int(eval_start_ts_ms + warmup_deficit_bars * bar_ms_modal)
        if (eval_start_ts_ms is not None and warmup_deficit_bars > 0)
        else None
    )

    # Optional ex-post survivorship check if ledger supplied
    if ledger_dir is not None:
        from rea_quant.ingest import load_ledger

        lb = load_ledger(ledger_dir, enforce_manifest_cutoff=False)
        lb.market_ohlcv = exec_ohlcv
        lb.market_manifest = ctx.get("manifest") or {}
        u_audit = validate_causal_universe(lb, archetype=spec.get("archetype"))
        for w in u_audit.get("warnings") or []:
            if w not in extra_warnings:
                extra_warnings.append(w)

    # Output directory & Unified TrialLedger (strategy root by default, flock-protected)
    out_root = Path(out_dir) if out_dir else (pkg_root / "replication")
    out_root.mkdir(parents=True, exist_ok=True)
    if trial_ledger_path is not None:
        tl_path = Path(trial_ledger_path)
    elif sp_in.is_dir() or spec_path.name == "strategy_spec.json":
        tl_path = pkg_root / "trial_ledger.jsonl"
    else:
        tl_path = out_root / "trial_ledger.jsonl"
    trial_ledger = TrialLedger(tl_path)

    def _run_once(k_params: dict[str, Any], run_mode: str = resolved_mode, delay_bars: int = 0) -> dict[str, Any]:
        if resolved_kernel == "passive_wick_ladder":
            return run_passive_wick_ladder_kernel(
                exec_ohlcv,
                params=k_params,
                funding_map=funding_ctx,
                mtf_map=mtf_ctx,
                timing=timing,
                initial_equity=initial_equity,
                maker_fee_bps=maker_fee_bps,
                taker_fee_bps=taker_fee_bps,
                slippage_bps=slippage_bps,
                since_ms=since_ms,
                until_ms=until_ms,
                universe_top_n=explicit_universe_top_n,
                benchmark_daily_rets=bench_daily_rets,
                rf_annual_pct=rf_annual_pct,
                warmup_end_ts_ms=warmup_end_ts_ms,
            )
        if resolved_kernel == "cross_sectional_rotational":
            eff_mode = "long_only" if run_mode == "both" else run_mode
            return run_cross_sectional_kernel(
                exec_ohlcv,
                params=k_params,
                funding_map=funding_ctx,
                manifest=ctx.get("manifest"),
                mode=eff_mode,
                initial_equity=initial_equity,
                maker_fee_bps=maker_fee_bps,
                taker_fee_bps=taker_fee_bps,
                slippage_bps=slippage_bps,
                since_ms=since_ms,
                until_ms=until_ms,
                universe_top_n=int(eff_universe_top_n or 80),
                timing_delay_bars=delay_bars,
                benchmark_daily_rets=bench_daily_rets,
                rf_annual_pct=rf_annual_pct,
                warmup_end_ts_ms=warmup_end_ts_ms,
            )
        if resolved_kernel == "pairs_spread":
            return run_pairs_spread_kernel(
                exec_ohlcv,
                params=k_params,
                funding_map=funding_ctx,
                initial_equity=initial_equity,
                maker_fee_bps=maker_fee_bps,
                taker_fee_bps=taker_fee_bps,
                slippage_bps=slippage_bps,
                since_ms=since_ms,
                until_ms=until_ms,
                benchmark_daily_rets=bench_daily_rets,
                rf_annual_pct=rf_annual_pct,
                warmup_end_ts_ms=warmup_end_ts_ms,
            )
        if resolved_kernel == "funding_carry":
            return run_funding_carry_kernel(
                exec_ohlcv,
                params=k_params,
                funding_map=funding_ctx,
                initial_equity=initial_equity,
                maker_fee_bps=maker_fee_bps,
                taker_fee_bps=taker_fee_bps,
                slippage_bps=slippage_bps,
                since_ms=since_ms,
                until_ms=until_ms,
                universe_top_n=explicit_universe_top_n,
                benchmark_daily_rets=bench_daily_rets,
                rf_annual_pct=rf_annual_pct,
                warmup_end_ts_ms=warmup_end_ts_ms,
            )
        return run_asymmetric_cta_kernel(
            exec_ohlcv,
            params=k_params,
            funding_map=funding_ctx,
            mtf_map=mtf_ctx,
            initial_equity=initial_equity,
            maker_fee_bps=maker_fee_bps,
            taker_fee_bps=taker_fee_bps,
            slippage_bps=slippage_bps,
            since_ms=since_ms,
            until_ms=until_ms,
            universe_top_n=explicit_universe_top_n,
            benchmark_daily_rets=bench_daily_rets,
            rf_annual_pct=rf_annual_pct,
            warmup_end_ts_ms=warmup_end_ts_ms,
        )

    # Primary execution (single frozen specification)
    primary_mode = "long_only" if (resolved_kernel == "cross_sectional_rotational" and resolved_mode == "both") else resolved_mode
    primary_res = _run_once(params, run_mode=primary_mode, delay_bars=0)
    _append_trial_from_result(
        trial_ledger,
        trial_name=f"replicate:{resolved_kernel}:{spec_variant}:{primary_mode}",
        kernel=resolved_kernel,
        eval_tag_watermark=watermark_tag,
        res=primary_res,
        extra={"timing": timing, "spec_sha256": spec_sha256[:16], "mode": primary_mode, "exec_tf": eff_exec_tf},
        rf_annual_pct=rf_annual_pct,
    )

    ablations: dict[str, Any] = {}
    if resolved_kernel == "cross_sectional_rotational" and resolved_mode == "both":
        ls_res = _run_once(params, run_mode="long_short_neutral", delay_bars=0)
        _append_trial_from_result(
            trial_ledger,
            trial_name=f"replicate:{resolved_kernel}:{spec_variant}:long_short_neutral",
            kernel=resolved_kernel,
            eval_tag_watermark=watermark_tag,
            res=ls_res,
            extra={"timing": timing, "spec_sha256": spec_sha256[:16], "mode": "long_short_neutral", "exec_tf": eff_exec_tf},
            rf_annual_pct=rf_annual_pct,
        )
        ablations["long_short_neutral"] = ls_res["headline"]

    # Dev-only Risk Audit (SHORT_GAMMA_STOP_PARADOX on passive_wick_ladder, timing parity {0,+1,+2} on XS)
    if risk_audit and is_dev:
        if resolved_kernel == "passive_wick_ladder":
            p_tight = dict(params, price_stop_pct=min(5.0, float(params.get("price_stop_pct") or 5.0)))
            p_struct = dict(params, price_stop_pct=None, max_rungs=min(6, int(params.get("max_rungs", 5))))
            r_tight = _run_once(p_tight)
            r_struct = _run_once(p_struct)
            _append_trial_from_result(trial_ledger, "risk_audit:tight_price_stop", resolved_kernel, watermark_tag, r_tight, rf_annual_pct=rf_annual_pct)
            _append_trial_from_result(trial_ledger, "risk_audit:structural_caps_only", resolved_kernel, watermark_tag, r_struct, rf_annual_pct=rf_annual_pct)
            paradox = bool(
                r_tight["headline"]["sharpe_ann"] < r_struct["headline"]["sharpe_ann"] - 0.15
                and r_tight["headline"]["roi_pct"] < r_struct["headline"]["roi_pct"]
            )
            ablations["risk_audit"] = {
                "tight_price_stop": r_tight["headline"],
                "structural_caps_only": r_struct["headline"],
                "short_gamma_stop_paradox": paradox,
            }
            if paradox and "SHORT_GAMMA_STOP_PARADOX" not in extra_warnings:
                extra_warnings.append("SHORT_GAMMA_STOP_PARADOX")
        elif resolved_kernel == "cross_sectional_rotational":
            tp_map: dict[str, Any] = {"delay_0": primary_res["headline"]}
            for d_bars in (1, 2):
                r_d = _run_once(params, run_mode=primary_mode, delay_bars=d_bars)
                _append_trial_from_result(
                    trial_ledger,
                    f"risk_audit:timing_delay_+{d_bars}",
                    resolved_kernel,
                    watermark_tag,
                    r_d,
                    rf_annual_pct=rf_annual_pct,
                )
                tp_map[f"delay_+{d_bars}"] = r_d["headline"]
            ablations["timing_parity"] = tp_map

    # Dev-only Component Ablations
    if ablate_components and is_dev:
        ab_specs: list[tuple[str, dict[str, Any]]] = []
        if resolved_kernel == "asymmetric_cta":
            ab_specs = [
                ("no_pyramiding", dict(params, enable_pyramiding=False)),
                ("equal_notional_no_inv_vol", dict(params, sizing_mode="equal_notional")),
                ("no_convex_trail", dict(params, use_convex_trail=False)),
                ("long_only", dict(params, directions=["LONG"])),
                ("short_only", dict(params, directions=["SHORT"])),
            ]
        elif resolved_kernel == "passive_wick_ladder":
            ab_specs = [
                ("no_entry_filters", dict(params, entry_filters=[])),
                ("long_only", dict(params, directions=["LONG"])),
                ("short_only", dict(params, directions=["SHORT"])),
            ]
        elif resolved_kernel == "cross_sectional_rotational":
            ab_specs = [
                ("equal_weight", dict(params, weighting="equal")),
                ("inv_vol_weight", dict(params, weighting="inv_vol")),
                ("no_hysteresis", dict(params, hysteresis_buffer=0)),
            ]
        elif resolved_kernel == "pairs_spread":
            ab_specs = [
                ("no_z_stop", dict(params, z_stop=None)),
                ("long_spread_only", dict(params, directions=["LONG"])),
                ("short_spread_only", dict(params, directions=["SHORT"])),
            ]
        elif resolved_kernel == "funding_carry":
            ab_specs = [
                ("always_on_baseline", dict(params, entry_ann_funding_pct=-999.0, exit_ann_funding_pct=-999.0)),
                ("high_threshold_10pct", dict(params, entry_ann_funding_pct=10.0, exit_ann_funding_pct=2.0)),
            ]
        for ab_name, ab_p in ab_specs:
            ab_res = _run_once(ab_p, run_mode=primary_mode)
            _append_trial_from_result(trial_ledger, f"ablation:{ab_name}", resolved_kernel, watermark_tag, ab_res, rf_annual_pct=rf_annual_pct)
            ablations[ab_name] = ab_res["headline"]

    # Compute Dual-Bound N_raw & N_eff_corr Lo(2002) HAC-DSR strictly filtered by split & post-warmup days
    split_filter = watermark_tag.lower()
    split_rows = trial_ledger.read_all(split=split_filter)
    trial_sharpes = [float(r["sr_native"]) for r in split_rows if r.get("sr_native") is not None]
    ret_mat = trial_ledger.load_return_matrix(split=split_filter)
    daily_df = primary_res["daily_mtm_df"]
    if not daily_df.empty and "is_warmup" in daily_df.columns:
        eff_daily_df = daily_df[~daily_df["is_warmup"].astype(bool)]
        warmup_days_excluded = int(daily_df["is_warmup"].astype(bool).sum())
    else:
        eff_daily_df = daily_df
        warmup_days_excluded = 0
    primary_rets = eff_daily_df["daily_mtm_ret"].to_numpy(dtype=float) if not eff_daily_df.empty else np.array([], dtype=float)
    dsr_dual = compute_dual_bound_dsr(
        primary_rets,
        trial_sharpes=trial_sharpes,
        return_matrix=ret_mat,
        n_raw_override=max(1, len(split_rows)),
        rf_annual_pct=rf_annual_pct,
        closed_roundtrips=primary_res["headline"].get("closed_roundtrips"),
    )

    claimed_vs_replicated: dict[str, Any] | None = None
    claimed_perf = spec.get("claimed_performance")
    if isinstance(claimed_perf, dict) and claimed_perf:
        cal_days = max(1, int(primary_res["window"].get("calendar_days", 1)))
        eff_days = int(primary_res["window"].get("effective_eval_days", cal_days))
        claimed_vs_replicated = {
            "claimed": claimed_perf,
            "replicated": {
                "calendar_days": cal_days,
                "effective_eval_days": eff_days,
                "roi_pct": round(float(primary_res["headline"]["roi_pct"]), 2),
                "cagr_pct": round(float(primary_res["headline"]["cagr_pct"]), 2),
                "excess_cagr_pct": round(float(primary_res["headline"]["excess_cagr_pct"]), 2),
                "sharpe_ann": round(float(primary_res["headline"]["sharpe_ann"]), 3),
                "sharpe_excess_ann": round(float(primary_res["headline"]["sharpe_excess_ann"]), 3),
                "realized_mdd_pct": round(float(primary_res["headline"]["realized_mdd_pct"]), 2),
                "peak_intraday_mdd_pct": round(float(primary_res["headline"]["peak_intraday_mdd_pct"]), 2),
                "win_rate": f"{float(primary_res['headline']['win_rate']):.1%}",
                "trades_count": int(primary_res["headline"]["trades_count"]),
                "closed_roundtrips": int(primary_res["headline"]["closed_roundtrips"]),
                "fee_model": f"maker={maker_fee_bps}bps, taker={taker_fee_bps}bps, slip={slippage_bps}bps + funding (Rf={rf_annual_pct:.1f}%)",
            },
        }

    all_warnings = list(dict.fromkeys([*(primary_res.get("warnings") or []), *extra_warnings]))
    report = {
        "schema": "rea-quant-replication/1",
        "source_mode": source_mode,
        "eval_tag": watermark_tag,
        "kernel": resolved_kernel,
        "mode": resolved_mode,
        "exec_tf": eff_exec_tf,
        "rf_annual_pct": round(float(rf_annual_pct), 4),
        "spec_variant": spec_variant,
        "timing": timing,
        "universe_top_n": eff_universe_top_n,
        "spec_sha256": spec_sha256,
        "lockbox_freeze_sha256": lockbox_freeze_sha256,
        "warmup": {
            "required_warmup_bars": int(required_warmup_bars),
            "actual_pre_since_bars": int(actual_pre_since_bars),
            "warmup_deficit_bars": int(warmup_deficit_bars),
            "warmup_days_excluded": int(warmup_days_excluded),
            "effective_eval_days": int(len(eff_daily_df)),
            "bar_interval_sec": round(float(modal_bar_sec), 2),
        },
        "window": primary_res["window"],
        "headline": primary_res["headline"],
        "claimed_vs_replicated": claimed_vs_replicated,
        "quarterly_stability": primary_res["quarterly_stability"],
        "dsr": dsr_dual,
        "warnings": all_warnings,
        "ablations": ablations,
    }

    # Persist artifacts
    (out_root / "sim_trades.json").write_text(
        json.dumps(primary_res["sim_trades"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    daily_df.to_csv(out_root / "daily_mtm_equity.csv", index=False)
    if primary_res.get("daily_holdings") is not None:
        (out_root / "daily_holdings.json").write_text(
            json.dumps(primary_res["daily_holdings"], indent=2, ensure_ascii=False), encoding="utf-8"
        )
    (out_root / "replication_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_root / "replication_report.md").write_text(_render_replication_md(report), encoding="utf-8")
    # Keep a read-only run-local snapshot of trial_ledger.jsonl when unified ledger lives at strategy root
    if trial_ledger_path is None and out_root.resolve() != tl_path.parent.resolve() and tl_path.exists():
        shutil.copy2(tl_path, out_root / "trial_ledger.jsonl")
        if trial_ledger.returns_path.exists():
            shutil.copy2(trial_ledger.returns_path, out_root / "trial_returns.json")

    return {
        "report": report,
        "sim_trades": primary_res["sim_trades"],
        "daily_mtm_df": daily_df,
        "out_dir": str(out_root),
    }
