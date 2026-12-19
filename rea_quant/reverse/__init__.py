"""Hypothesis tournaments, observability ceiling, causal replication, gap diagnosis & SHA-256 lockbox auditing."""

from rea_quant.reverse.entry_tournament import run_entry_reverse
from rea_quant.reverse.exit_tournament import run_exit_and_risk_reverse
from rea_quant.reverse.gap_diagnosis import (
    VirginLockboxBarrierError,
    audit_cash_regime_switch,
    audit_xs_selection,
    run_gap_diagnosis,
)
from rea_quant.reverse.kernels import (
    ALLOWED_KERNEL_PARAM_KEYS,
    compute_required_warmup_bars,
    compute_wilder_adx,
    validate_kernel_params,
)
from rea_quant.reverse.observability import run_observability_ceiling
from rea_quant.reverse.replicate import (
    ReplicationGovernanceError,
    resolve_replication_mode,
    run_replication,
)
from rea_quant.reverse.stats_lockbox import (
    FREQUENCY_SPLIT_TIERS,
    TOOL_PRIMITIVE_GAP_CODES,
    TrialLedger,
    classify_frequency_tier,
    compute_adaptive_mdd_limit,
    compute_adaptive_split_policy,
    compute_batch_dsr,
    compute_dsr_and_mintrl,
    compute_dual_bound_dsr,
    compute_effective_trials_corr,
    evaluate_virgin_lockbox,
    freeze_virgin_lockbox,
    masters_dual_stream_bar_shuffle,
    validate_lockbox_freeze_governance,
    verify_lockbox_for_eval,
)

__all__ = [
    "run_observability_ceiling",
    "run_entry_reverse",
    "run_exit_and_risk_reverse",
    "run_replication",
    "resolve_replication_mode",
    "ReplicationGovernanceError",
    "run_gap_diagnosis",
    "audit_xs_selection",
    "audit_cash_regime_switch",
    "VirginLockboxBarrierError",
    "ALLOWED_KERNEL_PARAM_KEYS",
    "validate_kernel_params",
    "compute_required_warmup_bars",
    "compute_wilder_adx",
    "FREQUENCY_SPLIT_TIERS",
    "TOOL_PRIMITIVE_GAP_CODES",
    "classify_frequency_tier",
    "compute_adaptive_split_policy",
    "compute_adaptive_mdd_limit",
    "compute_batch_dsr",
    "TrialLedger",
    "compute_dsr_and_mintrl",
    "compute_effective_trials_corr",
    "compute_dual_bound_dsr",
    "masters_dual_stream_bar_shuffle",
    "freeze_virgin_lockbox",
    "validate_lockbox_freeze_governance",
    "verify_lockbox_for_eval",
    "evaluate_virgin_lockbox",
]
