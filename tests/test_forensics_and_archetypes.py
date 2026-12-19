"""End-to-end verification across all 4 general synthetic strategy archetypes + reject gate."""

from __future__ import annotations

from pathlib import Path

from rea_quant.fixtures import generate_demo_bundle
from rea_quant.pipeline import dissect_bundle


def test_momentum_breakout_archetype(tmp_path: Path):
    bundle = generate_demo_bundle("momentum_breakout", seed=42)
    res = dissect_bundle(bundle, tmp_path / "mb")
    assert res["validation"]["ok"], res["validation"]["errors"]
    assert res["botness"]["verdict"] != "DISCRETIONARY_NO_BOT_FINGERPRINT"
    assert res["botness"]["primary_archetype"] == "trend_momentum_breakout"
    assert res["observability"]["verdict"] in ("OBSERVABLE", "WEAK_OBSERVABILITY")
    assert (tmp_path / "mb" / "STRATEGY.md").exists()
    assert (tmp_path / "mb" / "report.html").exists()
    assert (tmp_path / "mb" / "share-card.svg").exists()


def test_passive_wick_ladder_archetype(tmp_path: Path):
    bundle = generate_demo_bundle("passive_wick_ladder", seed=42)
    res = dissect_bundle(bundle, tmp_path / "pwl")
    assert res["validation"]["ok"], res["validation"]["errors"]
    assert res["botness"]["verdict"] == "CONFIRMED_SYSTEMATIC_BOT"
    assert res["botness"]["primary_archetype"] == "passive_wick_ladder"
    lad = res["forensics"]["ladder_and_ticks"]
    assert lad["arithmetic_exact"] >= 5
    assert lad["front_run_exact_2tick_rate"] >= 0.7
    sz = res["forensics"]["sizing_law"]
    assert sz["dominant_sizing_law"] == "discrete_notional_tiers"
    twap = res["forensics"]["exit_slicing"]
    assert twap["positions_with_3plus_equal_market_clips"] >= 5
    assert twap["median_adjacent_market_gap_sec"] is not None
    assert abs(twap["median_adjacent_market_gap_sec"] - 2.2) < 0.2


def test_funding_carry_archetype(tmp_path: Path):
    bundle = generate_demo_bundle("funding_carry", seed=42)
    res = dissect_bundle(bundle, tmp_path / "fc")
    assert res["validation"]["ok"], res["validation"]["errors"]
    assert res["botness"]["verdict"] in ("CONFIRMED_SYSTEMATIC_BOT", "LIKELY_SYSTEMATIC_OR_SEMI_AUTO")
    assert res["botness"]["primary_archetype"] == "funding_carry_arb"
    assert res["forensics"]["headline"]["carry_pnl_share"] >= 0.40


def test_discretionary_noise_is_honestly_rejected(tmp_path: Path):
    bundle = generate_demo_bundle("discretionary_noise", seed=42)
    res = dissect_bundle(bundle, tmp_path / "dn")
    assert res["validation"]["ok"], res["validation"]["errors"]
    assert res["botness"]["verdict"] == "DISCRETIONARY_NO_BOT_FINGERPRINT"
    assert res["botness"]["primary_archetype"] == "discretionary_or_unobservable"
    assert res["entry_reverse"]["status"] == "SKIPPED_DISCRETIONARY_GATE"
    assert res["observability"]["verdict"] == "UNOBSERVABLE_DO_NOT_AUTOMATE"
