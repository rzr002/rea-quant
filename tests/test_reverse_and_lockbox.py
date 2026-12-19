"""Tests for IID/HAC-DSR, Masters bar shuffle, SHA-256 virgin lockbox, and non-destructive review fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rea_quant.fixtures import generate_demo_bundle
from rea_quant.pipeline import dissect_bundle
from rea_quant.protocol import apply_review_answers, generate_review_tasks, validate_strategy_package
from rea_quant.reverse import (
    compute_dsr_and_mintrl,
    evaluate_virgin_lockbox,
    freeze_virgin_lockbox,
    masters_dual_stream_bar_shuffle,
)


def test_dsr_hac_and_variance_floor():
    rng = np.random.default_rng(7)
    r = rng.normal(0.002, 0.01, size=200)
    res1 = compute_dsr_and_mintrl(r, trial_sharpes=[0.2], n_eff_override=1.0)
    res20 = compute_dsr_and_mintrl(r, trial_sharpes=[0.2] * 20, n_eff_override=20.0)
    assert res1["status"] == "OK"
    # Increasing N_eff must strictly raise SR* hurdle and lower DSR even when trials have 0 empirical variance!
    assert res20["sr_star_hurdle"] > res1["sr_star_hurdle"]
    assert res20["dsr_conservative"] < res1["dsr_conservative"]
    assert res1["dsr_conservative"] <= min(res1["dsr_iid"], res1["dsr_hac"]) + 1e-9


def test_masters_dual_stream_shuffle_preserves_geometry_and_drift():
    rng = np.random.default_rng(11)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=100)))
    o = np.roll(c, 1)
    o[0] = 100.0
    h = np.maximum(o, c) * 1.005
    l = np.minimum(o, c) * 0.995
    df = pd.DataFrame({"ts_ms": np.arange(100) * 60_000, "open": o, "high": h, "low": l, "close": c, "volume": 1000.0})
    shuf = masters_dual_stream_bar_shuffle(df, seed=99)
    # Preserves valid OHLC geometry and exact start-to-end log drift
    assert (shuf["high"] >= np.maximum(shuf["open"], shuf["close"]) - 1e-9).all()
    assert (shuf["low"] <= np.minimum(shuf["open"], shuf["close"]) + 1e-9).all()
    orig_drift = np.log(df["close"].iloc[-1] / df["open"].iloc[0])
    shuf_drift = np.log(shuf["close"].iloc[-1] / shuf["open"].iloc[0])
    assert abs(orig_drift - shuf_drift) < 1e-6


def test_sha256_virgin_lockbox_tamper_and_oneshot_guard(tmp_path: Path):
    spec = {"archetype": "trend_momentum_breakout", "stop_pct": 5.0}
    fp, _ = freeze_virgin_lockbox(tmp_path, spec, data_sha256="abc123")

    # Tamper detection
    raw = fp.read_text(encoding="utf-8")
    fp.write_text(raw.replace("5.0", "9.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_virgin_lockbox(tmp_path, {"roi_pct": 10.0, "sharpe_ann": 2.0, "max_drawdown_pct": -3.0})

    # Restore valid frozen file -> first eval succeeds
    fp.write_text(raw, encoding="utf-8")
    out = evaluate_virgin_lockbox(tmp_path, {"roi_pct": 12.5, "sharpe_ann": 2.1, "max_drawdown_pct": -4.2})
    assert out["verdict"] == "PASS"

    # Second eval on spent lockbox MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="already unsealed"):
        evaluate_virgin_lockbox(tmp_path, {"roi_pct": 12.5, "sharpe_ann": 2.1, "max_drawdown_pct": -4.2})


def test_review_fusion_never_mutates_observed_metrics(tmp_path: Path):
    bundle = generate_demo_bundle("passive_wick_ladder", seed=42)
    out = tmp_path / "rev"
    dissect_bundle(bundle, out)
    before_pnl = json.loads((out / "forensics.json").read_text())["forensics"]["headline"]["net_pnl_usd"]

    tasks = generate_review_tasks(out)
    assert (out / "review_tasks.json").exists()
    ans_path = out / "review_answers.json"
    ans = json.loads(ans_path.read_text(encoding="utf-8"))
    if ans["answers"]:
        ans["answers"][0]["resolution"] = "confirmed_ladder_bot"
        ans["answers"][0]["notes"] = "Verified against venue order tape"
        ans_path.write_text(json.dumps(ans, indent=2), encoding="utf-8")

    fused = apply_review_answers(out, reviewer="tester-agent")
    assert fused["reviewed_by"] == "tester-agent"
    after_pnl = json.loads((out / "forensics.json").read_text())["forensics"]["headline"]["net_pnl_usd"]
    assert before_pnl == after_pnl
    assert validate_strategy_package(out)["ok"]
