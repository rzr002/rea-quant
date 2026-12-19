"""Deterministic forensics package."""

from rea_quant.forensics.botness import score_botness_and_archetype
from rea_quant.forensics.changepoint import detect_structural_changepoint
from rea_quant.forensics.decomposition import run_edge_decomposition_and_kill_switches
from rea_quant.forensics.execution import (
    enrich_positions_mae_mfe,
    extract_windowed_daily_twr,
    run_execution_forensics,
)
from rea_quant.forensics.feasibility import compute_feasibility_and_barriers
from rea_quant.forensics.markout import compute_markout_and_copy_decay

__all__ = [
    "detect_structural_changepoint",
    "run_execution_forensics",
    "enrich_positions_mae_mfe",
    "extract_windowed_daily_twr",
    "compute_markout_and_copy_decay",
    "run_edge_decomposition_and_kill_switches",
    "score_botness_and_archetype",
    "compute_feasibility_and_barriers",
]
