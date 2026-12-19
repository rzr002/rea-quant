"""End-to-end deterministic dissection orchestrator (`dissect_bundle`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.forensics import (
    compute_feasibility_and_barriers,
    compute_markout_and_copy_decay,
    extract_windowed_daily_twr,
    run_edge_decomposition_and_kill_switches,
    run_execution_forensics,
    score_botness_and_archetype,
)
from rea_quant.ingest.market_data import validate_causal_universe
from rea_quant.protocol import validate_strategy_package, write_strategy_package
from rea_quant.report import write_html_report, write_share_card
from rea_quant.reverse import (
    TrialLedger,
    compute_dsr_and_mintrl,
    run_entry_reverse,
    run_exit_and_risk_reverse,
    run_observability_ceiling,
)
from rea_quant.schema import LedgerBundle
from rea_quant.store import persist_ledger_sqlite


def _extract_daily_returns(bundle: LedgerBundle) -> np.ndarray:
    _, daily_rets, _, _, _ = extract_windowed_daily_twr(bundle)
    return daily_rets.to_numpy(dtype=float) if not daily_rets.empty else np.array([], dtype=float)


def dissect_bundle(
    bundle: LedgerBundle,
    out_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full deterministic REA quant reverse-engineering pipeline on a LedgerBundle."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # 1. Execution forensics & MAE/MFE enrichment
    forensics = run_execution_forensics(bundle)

    # 2. Multi-horizon Markout & Copy-Decay curve
    markout = compute_markout_and_copy_decay(bundle)

    # 3. 4-Way Edge Decomposition & Kill-Switches
    decomp = run_edge_decomposition_and_kill_switches(bundle, forensics, markout, seed=seed)

    # 4. General Bot-ness Gate & 7-Archetype Classifier
    botness = score_botness_and_archetype(bundle, forensics, markout, decomp)

    # 4b. Survivorship-Free Causal Universe Audit
    universe_audit = validate_causal_universe(bundle, archetype=botness["primary_archetype"])

    # 5. Causal Purged-CV Observability Ceiling
    obs = run_observability_ceiling(bundle)
    if obs.get("microstructure_spread_capture_unreplicable"):
        ks_list = decomp.setdefault("kill_switches", [])
        if not any(k.get("code") == "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" for k in ks_list):
            mm_g = obs.get("microstructure_gate") or {}
            ks_list.append(
                {
                    "code": "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE",
                    "severity": "CRITICAL",
                    "evidence": "; ".join(mm_g.get("reasons") or ["Sub-bar/L2 spread-capture microstructure unreplicable on coarse OHLCV."]),
                }
            )

    # 5b. Feasibility, Data-Granularity & Infrastructure Barrier Gate (`v0.3.3`)
    feasibility = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics=forensics,
        markout=markout,
        decomp=decomp,
        botness=botness,
        obs=obs,
        universe_audit=universe_audit,
    )

    # 6. Entry & Exit Hypothesis Tournaments + Faithful/Hardened Dual Specs
    entry_rev = run_entry_reverse(bundle, obs, botness)
    exit_rev = run_exit_and_risk_reverse(bundle, forensics, botness, entry_rev)

    # 7. Append-Only Trial Ledger + IID & Lo(2002) HAC Deflated Sharpe Ratio
    ledger = TrialLedger(root / "trial_ledger.jsonl")
    daily_rets = _extract_daily_returns(bundle)
    if len(daily_rets) >= 6:
        sr_native = float(np.mean(daily_rets) / max(np.std(daily_rets, ddof=1), 1e-12))
    else:
        # Fallback to trade-level returns for very short-window samples (explicitly tagged)
        trade_rets = np.array([p.return_pct_unlev for p in bundle.positions if p.close_ts_ms is not None], dtype=float)
        daily_rets = trade_rets
        sr_native = float(np.mean(trade_rets) / max(np.std(trade_rets, ddof=1), 1e-12)) if len(trade_rets) >= 6 else 0.0

    # Log headline book + tournament trials into trial ledger for honest N_eff accounting
    cta_prim_trials = len(
        ((((exit_rev.get("dual_spec") or {}).get("kernel_params") or {}).get("asymmetric_cta") or {})
         .get("entry_primitive_audit", {})
         .get("primitives"))
        or {}
    )
    n_tourn_trials = max(
        1,
        len(entry_rev.get("sparse_candidate_rules", []))
        + len((entry_rev.get("passive_anchor_tournament") or {}).get("models", []))
        + len(exit_rev.get("tournament", []))
        + cta_prim_trials,
    )
    ledger.append(
        trial_name=f"dissect:{bundle.name}",
        rule_family=botness["primary_archetype"],
        split="dev",
        T=len(daily_rets),
        sr_native=sr_native,
        extra={"n_tourn_trials": n_tourn_trials},
    )
    existing_trials = [float(x["sr_native"]) for x in ledger.read_all()]
    dsr = compute_dsr_and_mintrl(
        daily_rets,
        trial_sharpes=existing_trials,
        n_eff_override=float(max(len(existing_trials), n_tourn_trials)),
    )

    analysis: dict[str, Any] = {
        "fingerprint": bundle.fingerprint_dict(),
        "era_slice": bundle.metadata.get("era_slice"),
        "universe_audit": universe_audit,
        "forensics": forensics,
        "markout": markout,
        "decomposition": decomp,
        "botness": botness,
        "observability": obs,
        "feasibility": feasibility,
        "entry_reverse": entry_rev,
        "exit_reverse": exit_rev,
        "dsr": dsr,
        "readers": ["tools"],
    }

    # 8. Persist SQLite ledger + STRATEGY.md layered package + offline report.html + share-card.svg
    persist_ledger_sqlite(bundle, root / "ledger.sqlite")
    write_strategy_package(root, bundle, analysis)
    write_html_report(root, bundle, analysis)
    write_share_card(root, bundle, analysis)
    validation = validate_strategy_package(root)
    analysis["validation"] = validation
    return analysis
