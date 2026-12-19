"""Comprehensive v0.7.0 upgrade tests: warmup isolation, 4-tier split, 3-state lockbox, P0 fixes, 3 primitives & offline UI."""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import rea_quant
from rea_quant.cli import main as cli_main
from rea_quant.ingest.market_data import fetch_market_data_standalone, load_local_market_context
from rea_quant.protocol import validate_strategy_package, write_text_spec_package
from rea_quant.report import (
    load_batch_audit_view,
    load_strategy_view,
    render_leaderboard_html,
    render_leaderboard_report,
    render_strategy_html,
    render_strategy_report,
    render_view_card_svg,
)
from rea_quant.reverse import (
    ReplicationGovernanceError,
    TrialLedger,
    compute_batch_dsr,
    compute_dsr_and_mintrl,
    evaluate_virgin_lockbox,
    freeze_virgin_lockbox,
    resolve_replication_mode,
    run_replication,
    validate_lockbox_freeze_governance,
)
from rea_quant.reverse.kernels import (
    build_kernel_symbol_features,
    compute_cta_exit_signals,
    compute_cta_primitive_signals,
    compute_quarterly_stability,
    compute_required_warmup_bars,
    compute_wilder_adx,
    summarize_kernel_result,
    validate_kernel_params,
)
from rea_quant.reverse.kernels.asymmetric_cta import run_asymmetric_cta_kernel
from rea_quant.reverse.kernels.cross_sectional import run_cross_sectional_kernel
from rea_quant.reverse.kernels.spread_and_carry import run_funding_carry_kernel
from rea_quant.reverse.stats_lockbox import (
    classify_frequency_tier,
    compute_adaptive_mdd_limit,
    compute_adaptive_split_policy,
)


def _make_ohlcv_df(
    start_ts_ms: int,
    n: int,
    bar_ms: int = 86_400_000,
    closes: np.ndarray | None = None,
    quote_vol: float = 50_000_000.0,
    funding_rate: float = 0.0,
    spread_pct: float = 0.015,
) -> pd.DataFrame:
    ts = np.arange(n, dtype=np.int64) * bar_ms + start_ts_ms
    if closes is None:
        rng = np.random.default_rng(7)
        closes = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.02, size=n)))
    closes = np.asarray(closes, dtype=float)
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) * (1.0 + spread_pct)
    lows = np.minimum(opens, closes) * (1.0 - spread_pct)
    vols = quote_vol / np.maximum(closes, 1e-6)
    return pd.DataFrame(
        {
            "ts_ms": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "quote_volume": np.full(n, quote_vol, dtype=float),
            "funding_rate": np.full(n, funding_rate, dtype=float),
        }
    )


def _write_market_dir(mkt_dir: Path, dfs: dict[str, pd.DataFrame], spot_dfs: dict[str, pd.DataFrame] | None = None) -> None:
    mkt_dir.mkdir(parents=True, exist_ok=True)
    for sym, df in dfs.items():
        df.to_csv(mkt_dir / f"{sym}.csv.gz", index=False, compression="gzip")
    if spot_dfs:
        sdir = mkt_dir / "spot"
        sdir.mkdir(parents=True, exist_ok=True)
        for sym, sdf in spot_dfs.items():
            sdf.to_csv(sdir / f"{sym}.csv.gz", index=False, compression="gzip")


def _base_text_spec(
    name: str = "test_cta_v070",
    archetype: str = "trend_momentum_breakout",
    timeframe: str = "1d",
    kernel_params: dict[str, Any] | None = None,
    enabled_directions: list[str] | None = None,
    traffic_light: str = "GREEN",
    barrier_codes: list[str] | None = None,
) -> dict[str, Any]:
    tier_map = {
        "GREEN": "LOW_RETAIL_VIABLE",
        "YELLOW": "MEDIUM_NEEDS_TICK_DATA",
        "RED": "HIGH_INSTITUTIONAL_BARRIER",
        "BLACK": "REJECTED_DISCRETIONARY",
    }
    return {
        "source_mode": "text_spec",
        "name": name,
        "source_meta": {"title": f"Title {name}", "source_type": "paper", "author_or_channel": "TestLab"},
        "feasibility": {
            "traffic_light": traffic_light,
            "tier": tier_map[traffic_light],
            "barrier_codes": barrier_codes or [],
            "rationale": "Deterministic bar-level rule.",
        },
        "rule_provenance": {
            "explicit_rules": ["Breakout entry with causal stop"],
            "inferred_params~": {"slippage_bps~": 5.0},
            "unresolved_gaps": [],
        },
        "claimed_performance": {"window": "2023-2025", "cagr_pct": "35%", "sharpe": "1.8"},
        "archetype": archetype,
        "timeframe": timeframe,
        "universe_symbols": ["BTCUSDT", "ETHUSDT"],
        "kernel_params": kernel_params
        or {
            "asymmetric_cta": {
                "entry_primitive": "donchian_breakout",
                "entry_lookback": 20,
                "exit_primitive": "donchian_exit",
                "exit_lookback": 10,
                "trend_ma_period": 50,
                "init_sl_atr": 2.0,
            }
        },
        "faithful_spec": {"enabled_directions": enabled_directions or ["LONG"]},
        "hardened_spec": {"enabled_directions": enabled_directions or ["LONG"]},
    }


# ---------------------------------------------------------------------------
# 1. Warmup Pre-Roll Derivation, Isolation & >=45d Quarterly Stability
# ---------------------------------------------------------------------------


def test_v070_warmup_derivation_and_eval_isolation(tmp_path: Path) -> None:
    # Deterministic required warmup derivation across kernels & filters
    cta_sma200 = {
        "kernel_params": {
            "asymmetric_cta": {
                "entry_primitive": "donchian_breakout",
                "entry_lookback": 20,
                "trend_ma_period": 200,
                "exit_primitive": "donchian_exit",
                "exit_lookback": 10,
            }
        }
    }
    assert compute_required_warmup_bars(cta_sma200, "asymmetric_cta", 86_400.0) == 202

    cta_adx = {
        "kernel_params": {
            "asymmetric_cta": {
                "entry_primitive": "ema_cross",
                "fast_ema_span": 9,
                "slow_ema_span": 21,
                "entry_filters": [{"feature": "adx_14", "op": ">=", "threshold": 20.0, "direction": "BOTH"}],
            }
        }
    }
    assert compute_required_warmup_bars(cta_adx, "asymmetric_cta", 86_400.0) >= 30

    pairs_ols = {"kernel_params": {"pairs_spread": {"hedge_mode": "rolling_ols", "beta_window": 120, "z_window": 21}}}
    assert compute_required_warmup_bars(pairs_ols, "pairs_spread", 3600.0) == 143

    # End-to-end replicate warmup check: short pre-since triggers WARMUP_EATS_EVAL_WINDOW & marks is_warmup
    day0 = 1_704_067_200_000  # 2024-01-01T00:00:00Z
    n = 260
    t_idx = np.arange(n, dtype=float)
    btc_c = 40_000.0 * np.exp(0.002 * t_idx + 0.08 * np.sin(t_idx / 11.0))
    eth_c = 2_200.0 * np.exp(0.0018 * t_idx + 0.09 * np.cos(t_idx / 9.0))
    mkt = tmp_path / "mkt"
    _write_market_dir(
        mkt,
        {
            "BTCUSDT": _make_ohlcv_df(day0, n, closes=btc_c),
            "ETHUSDT": _make_ohlcv_df(day0, n, closes=eth_c),
        },
    )
    pkg = tmp_path / "pkg"
    spec = _base_text_spec()  # trend_ma_period=50 -> req=52 bars
    write_text_spec_package(pkg, spec)

    # Case A: only 10 pre-since bars (< 52 required) -> WARMUP_EATS_EVAL_WINDOW + 42 warmup days isolated
    since_short = day0 + 10 * 86_400_000
    res_short = run_replication(pkg, mkt, out_dir=pkg / "rep_short", since=since_short, eval_tag="DEV")
    rep_s = res_short["report"]
    assert "WARMUP_EATS_EVAL_WINDOW" in rep_s["warnings"]
    assert rep_s["warmup"]["required_warmup_bars"] == 52
    assert rep_s["warmup"]["actual_pre_since_bars"] == 10
    assert rep_s["warmup"]["warmup_deficit_bars"] == 42
    daily_s = pd.read_csv(pkg / "rep_short" / "daily_mtm_equity.csv")
    assert "is_warmup" in daily_s.columns
    assert "btc_benchmark_daily_ret" in daily_s.columns
    assert int(daily_s["is_warmup"].astype(bool).sum()) == 42
    assert rep_s["window"]["effective_eval_days"] == len(daily_s) - 42
    assert daily_s["btc_benchmark_daily_ret"].notna().sum() > 200
    # Quarterly stability only includes complete quarters >= 45 valid days
    for q in rep_s["quarterly_stability"]:
        assert q["days"] >= 45

    # Case B: 60 pre-since bars (>= 52 required) -> ZERO warmup warning, 0 is_warmup rows
    since_ok = day0 + 60 * 86_400_000
    res_ok = run_replication(pkg, mkt, out_dir=pkg / "rep_ok", since=since_ok, eval_tag="DEV")
    rep_o = res_ok["report"]
    assert "WARMUP_EATS_EVAL_WINDOW" not in rep_o["warnings"]
    assert rep_o["warmup"]["warmup_deficit_bars"] == 0
    daily_o = pd.read_csv(pkg / "rep_ok" / "daily_mtm_equity.csv")
    assert int(daily_o["is_warmup"].astype(bool).sum()) == 0


# ---------------------------------------------------------------------------
# 2. 4-Tier Frequency Split & Adaptive MDD Calibration
# ---------------------------------------------------------------------------


def test_v070_four_tier_split_and_adaptive_mdd() -> None:
    assert classify_frequency_tier({"timeframe": "5m"}) == "intraday_hf"
    assert classify_frequency_tier({"timeframe": "4h"}) == "swing_hourly"
    assert classify_frequency_tier({"timeframe": "1d"}) == "daily_weekly"
    assert (
        classify_frequency_tier(
            {"timeframe": "1d", "kernel_params": {"asymmetric_cta": {"rebalance_every_bars": 30}}}
        )
        == "monthly_macro"
    )

    # Adaptive minimum Virgin days scales strictly from DEV trade rate (zero Virgin peeking)
    pol_slow = compute_adaptive_split_policy(
        {"timeframe": "1d"},
        replication_report_doc={"window": {"effective_eval_days": 400}, "headline": {"closed_roundtrips": 10}},
    )
    assert pol_slow["tier"] == "daily_weekly"
    assert pol_slow["base_min_virgin_days"] == 120
    # 10 trades in 400d -> 0.025/day -> 10 / 0.025 = 400d adaptive min Virgin window
    assert pol_slow["adaptive_min_virgin_days"] == 400

    # Adaptive MDD budget clamped strictly in [-30.0%, -12.0%]
    assert compute_adaptive_mdd_limit({"headline": {"peak_intraday_mdd_pct": -4.0, "ann_vol_pct": 8.0}}) == -12.0
    assert compute_adaptive_mdd_limit({"headline": {"peak_intraday_mdd_pct": -16.0, "ann_vol_pct": 18.0}}) == -20.0
    assert compute_adaptive_mdd_limit({"headline": {"peak_intraday_mdd_pct": -35.0, "ann_vol_pct": 60.0}}) == -30.0

    # DEV shorter than tier minimum triggers DEV_WINDOW_SHORTER_THAN_TIER_MIN
    gov = validate_lockbox_freeze_governance(
        _base_text_spec(timeframe="1d"),
        replication_report_doc={
            "exec_tf": "1d",
            "window": {"effective_eval_days": 100},
            "headline": {"roi_pct": 15.0},
            "dsr": {"underpowered_track_record": False},
            "quarterly_stability": [{"quarter": "2024Q1", "days": 90, "roi_pct": 15.0}],
        },
    )
    assert not gov["ok"]
    assert "DEV_WINDOW_SHORTER_THAN_TIER_MIN" in gov["warnings"]


# ---------------------------------------------------------------------------
# 3. Rf=4% Metrics, Sharpe Inversion Alert, HTAR end_of_window Fix & UTC TSMOM
# ---------------------------------------------------------------------------


def test_v070_rf_excess_sharpe_inversion_htar_and_utc_tsmom() -> None:
    # Construct daily series where arithmetic mean > 0 yet geometric product < 1 (+50%, -40% repeating)
    n_days = 100
    rets = np.array([0.50 if i % 2 == 0 else -0.40 for i in range(n_days)], dtype=float)
    eq = 10_000.0 * np.cumprod(1.0 + rets)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D", tz="UTC").strftime("%Y-%m-%d").tolist()
    daily_df = pd.DataFrame(
        {
            "date_utc": dates,
            "mtm_equity": eq,
            "daily_mtm_ret": rets,
            "daily_mtm_pnl": np.diff(np.concatenate([[10_000.0], eq])),
            "realized_daily_pnl": np.zeros(n_days),
            "active_positions_count": np.ones(n_days, dtype=int),
            "gross_exposure_pct": np.full(n_days, 100.0),
            "cash_regime_on": np.zeros(n_days, dtype=bool),
            "is_warmup": np.zeros(n_days, dtype=bool),
            "btc_benchmark_daily_ret": np.zeros(n_days),
        }
    )
    # Include a massive end_of_window winner that would inflate HTAR if not excluded
    sim_trades = [
        {"symbol": "BTCUSDT", "open_ts_ms": 0, "close_ts_ms": 10_000, "net_pnl_usd": 50.0, "exit_reason": "take_profit"},
        {"symbol": "BTCUSDT", "open_ts_ms": 0, "close_ts_ms": 10_000, "net_pnl_usd": -40.0, "exit_reason": "init_sl"},
        {"symbol": "BTCUSDT", "open_ts_ms": 0, "close_ts_ms": 100_000_000, "net_pnl_usd": 500.0, "exit_reason": "end_of_window"},
    ]
    summary = summarize_kernel_result(
        sim_trades=sim_trades,
        daily_df=daily_df,
        initial_equity=10_000.0,
        realized_equity_trace=[10_000.0, float(eq[-1])],
        worst_intraday_equity_trace=eq.tolist(),
        total_turnover_usd=50_000.0,
        start_ts_ms=1_704_067_200_000,
        end_ts_ms=1_704_067_200_000 + n_days * 86_400_000,
        rf_annual_pct=4.0,
    )
    hl = summary["headline"]
    assert hl["roi_pct"] < 0.0
    assert hl["sharpe_ann"] > 0.0
    assert hl["sharpe_log_excess_ann"] < 0.0
    assert "ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE" in summary["warnings"]
    assert hl["trades_count"] == 3
    assert hl["closed_roundtrips"] == 2
    assert hl["htar"] == pytest.approx(1.0, abs=1e-4)
    for k in (
        "cagr_pct",
        "excess_cagr_pct",
        "sharpe_excess_ann",
        "sharpe_log_excess_ann",
        "calmar_excess",
        "ann_vol_pct",
        "active_days",
        "exposure_pct",
        "closed_roundtrips",
    ):
        assert k in hl

    # Quarterly stability ignores <45d partial quarters
    short_df = daily_df.iloc[:30].copy()
    assert compute_quarterly_stability(short_df, min_quarter_days=45) == []

    # UTC-aligned TSMOM rebalance anchor: slicing 3 leading bars does NOT shift UTC rebalance timestamps
    day0 = 1_704_067_200_000
    full_df = _make_ohlcv_df(day0, 120, bar_ms=86_400_000, closes=100.0 * np.exp(np.linspace(0.0, 0.6, 120)))
    sub_df = full_df.iloc[3:].reset_index(drop=True)
    sl_full, _, _, _ = compute_cta_primitive_signals(full_df, entry_primitive="tsmom", tsmom_lookback=10, rebalance_every_bars=7)
    sl_sub, _, _, _ = compute_cta_primitive_signals(sub_df, entry_primitive="tsmom", tsmom_lookback=10, rebalance_every_bars=7)
    ts_full = set(full_df.loc[sl_full, "ts_ms"].tolist())
    ts_sub = set(sub_df.loc[sl_sub, "ts_ms"].tolist())
    overlap_ts = set(sub_df["ts_ms"].iloc[20:].tolist())
    assert (ts_full & overlap_ts) == (ts_sub & overlap_ts)
    assert len(ts_full & overlap_ts) >= 10


# ---------------------------------------------------------------------------
# 4. 3-State Virgin Lockbox, --from-report, Positive MDD Guard & Anti-Tamper
# ---------------------------------------------------------------------------


def test_v070_three_state_lockbox_positive_mdd_and_from_report(tmp_path: Path) -> None:
    spec = _base_text_spec()
    rep_dev_mock = {
        "exec_tf": "1d",
        "mode": "long_only",
        "window": {"effective_eval_days": 400, "calendar_days": 400},
        "headline": {"roi_pct": 28.0, "peak_intraday_mdd_pct": -14.0, "ann_vol_pct": 22.0, "closed_roundtrips": 25},
        "dsr": {"underpowered_track_record": False},
        "quarterly_stability": [{"quarter": f"2024Q{q}", "days": 90, "roi_pct": 6.0} for q in (1, 2, 3, 4)],
    }

    # Positive MDD rejected with ValueError
    d_pos = tmp_path / "lb_pos"
    freeze_virgin_lockbox(d_pos, spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    with pytest.raises(ValueError, match="<= 0.0"):
        evaluate_virgin_lockbox(d_pos, {"roi_pct": 12.0, "sharpe_ann": 1.2, "max_drawdown_pct": 8.5})

    # State 1: Catastrophic loss / MDD breach -> FAIL
    d_fail = tmp_path / "lb_fail"
    freeze_virgin_lockbox(d_fail, spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    r_fail = evaluate_virgin_lockbox(
        d_fail,
        {
            "roi_pct": -8.0,
            "excess_cagr_pct": -12.0,
            "sharpe_ann": -0.5,
            "sharpe_excess_ann": -0.7,
            "calmar_excess": -0.5,
            "max_drawdown_pct": -22.0,
            "closed_roundtrips": 2,
            "exposure_pct": 5.0,
        },
    )
    assert r_fail["verdict"] == "FAIL"

    # State 2: Low trades / cash sit-out without catastrophe -> INCONCLUSIVE
    d_inc = tmp_path / "lb_inc"
    freeze_virgin_lockbox(d_inc, spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    r_inc = evaluate_virgin_lockbox(
        d_inc,
        {
            "roi_pct": 0.0,
            "excess_cagr_pct": -4.0,
            "sharpe_ann": 0.0,
            "sharpe_excess_ann": 0.0,
            "calmar_excess": 0.0,
            "max_drawdown_pct": 0.0,
            "closed_roundtrips": 0,
            "exposure_pct": 0.0,
        },
    )
    assert r_inc["verdict"] == "INCONCLUSIVE"

    # State 3: funding_carry without Spot feed -> INCONCLUSIVE_BASIS_PROXY
    d_bp = tmp_path / "lb_bp"
    fc_spec = _base_text_spec(archetype="funding_carry_arb", kernel_params={"funding_carry": {"entry_ann_funding_pct": 5.0}})
    freeze_virgin_lockbox(d_bp, fc_spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    r_bp = evaluate_virgin_lockbox(
        d_bp,
        {
            "roi_pct": 14.0,
            "excess_cagr_pct": 10.0,
            "sharpe_ann": 2.4,
            "sharpe_excess_ann": 1.9,
            "calmar_excess": 2.5,
            "max_drawdown_pct": -4.0,
            "closed_roundtrips": 15,
            "exposure_pct": 65.0,
            "kernel": "funding_carry",
            "warnings": ["SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED"],
        },
    )
    assert r_bp["verdict"] == "INCONCLUSIVE_BASIS_PROXY"

    # State 4: --from-report direct wiring validates eval_tag & SHA-256 and produces PASS
    d_pass = tmp_path / "lb_pass"
    _, sha_p = freeze_virgin_lockbox(d_pass, spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    real_sha = sha_p.read_text(encoding="utf-8").strip().split()[0]

    bad_tag_rep = d_pass / "rep_dev.json"
    bad_tag_rep.write_text(json.dumps({"eval_tag": "DEV", "lockbox_freeze_sha256": real_sha, "headline": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="VIRGIN_LOCKBOX"):
        evaluate_virgin_lockbox(d_pass, from_report=bad_tag_rep)

    bad_sha_rep = d_pass / "rep_bad_sha.json"
    bad_sha_rep.write_text(json.dumps({"eval_tag": "VIRGIN_LOCKBOX", "lockbox_freeze_sha256": "0" * 64, "headline": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="lockbox_freeze_sha256 mismatch"):
        evaluate_virgin_lockbox(d_pass, from_report=bad_sha_rep)

    good_rep = d_pass / "rep_virgin.json"
    good_rep.write_text(
        json.dumps(
            {
                "eval_tag": "VIRGIN_LOCKBOX",
                "lockbox_freeze_sha256": real_sha,
                "kernel": "asymmetric_cta",
                "window": {"effective_eval_days": 165},
                "headline": {
                    "roi_pct": 22.0,
                    "cagr_pct": 55.0,
                    "excess_cagr_pct": 51.0,
                    "sharpe_ann": 1.6,
                    "sharpe_excess_ann": 1.45,
                    "calmar_excess": 3.2,
                    "peak_intraday_mdd_pct": -11.0,
                    "closed_roundtrips": 14,
                    "exposure_pct": 48.0,
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )
    r_pass = evaluate_virgin_lockbox(d_pass, from_report=good_rep)
    assert r_pass["verdict"] == "PASS"
    assert r_pass["checks"]["sample_pass"] is True
    assert r_pass["checks"]["window_sufficient"] is True

    # State 5: Holdout window shorter than adaptive min_holdout_calendar_days (150 < 160) -> INCONCLUSIVE
    d_short = tmp_path / "lb_short_window"
    _, sha_s = freeze_virgin_lockbox(d_short, spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    s_sha = sha_s.read_text(encoding="utf-8").strip().split()[0]
    rep_dir_s = d_short / "rep_virgin"
    rep_dir_s.mkdir()
    (rep_dir_s / "replication_report.json").write_text(
        json.dumps(
            {
                "eval_tag": "VIRGIN_LOCKBOX",
                "lockbox_freeze_sha256": s_sha,
                "kernel": "asymmetric_cta",
                "window": {"effective_eval_days": 150},
                "headline": {
                    "roi_pct": 22.0,
                    "cagr_pct": 55.0,
                    "excess_cagr_pct": 51.0,
                    "sharpe_ann": 1.6,
                    "sharpe_excess_ann": 1.45,
                    "calmar_excess": 3.2,
                    "peak_intraday_mdd_pct": -11.0,
                    "closed_roundtrips": 14,
                    "exposure_pct": 48.0,
                },
                "warnings": [],
            }
        ),
        encoding="utf-8",
    )
    # Also verifies directory path support on from_report!
    r_short = evaluate_virgin_lockbox(d_short, from_report=rep_dir_s)
    assert r_short["verdict"] == "INCONCLUSIVE"
    assert r_short["checks"]["window_sufficient"] is False

    # State 6: funding_carry continuous hold (exposure=100%, closed_roundtrips=0 at end_of_window)
    d_fc_hold = tmp_path / "lb_fc_hold"
    freeze_virgin_lockbox(d_fc_hold, fc_spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    r_fc_bp = evaluate_virgin_lockbox(
        d_fc_hold,
        {
            "roi_pct": 14.0,
            "excess_cagr_pct": 10.0,
            "sharpe_ann": 2.4,
            "sharpe_excess_ann": 1.9,
            "calmar_excess": 2.5,
            "max_drawdown_pct": -4.0,
            "closed_roundtrips": 0,
            "exposure_pct": 100.0,
            "effective_eval_days": 165,
            "kernel": "funding_carry",
            "warnings": ["SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED"],
        },
    )
    assert r_fc_bp["verdict"] == "INCONCLUSIVE_BASIS_PROXY"

    d_fc_real = tmp_path / "lb_fc_real"
    freeze_virgin_lockbox(d_fc_real, fc_spec, "sha", replication_report_doc=rep_dev_mock, mode="long_only", exec_tf="1d")
    r_fc_pass = evaluate_virgin_lockbox(
        d_fc_real,
        {
            "roi_pct": 14.0,
            "excess_cagr_pct": 10.0,
            "sharpe_ann": 2.4,
            "sharpe_excess_ann": 1.9,
            "calmar_excess": 2.5,
            "max_drawdown_pct": -4.0,
            "closed_roundtrips": 0,
            "exposure_pct": 100.0,
            "effective_eval_days": 165,
            "kernel": "funding_carry",
            "warnings": [],
        },
    )
    assert r_fc_pass["verdict"] == "PASS"


def test_v070_mode_auto_pure_short_xs_and_lockbox_tamper_guard(tmp_path: Path) -> None:
    # --mode auto enables L/S for XS with top_k_short > 0 and allows pure short top_k_long=0
    xs_short_spec = _base_text_spec(
        name="xs_pure_short",
        archetype="cross_sectional_stat_arb",
        timeframe="1d",
        kernel_params={
            "cross_sectional_rotational": {
                "factor": "ret_7d",
                "top_k_long": 0,
                "top_k_short": 2,
                "min_history_bars": 5,
                "rebalance_interval_hours": 24,
            }
        },
        enabled_directions=["SHORT"],
    )
    assert resolve_replication_mode(xs_short_spec, "cross_sectional_rotational", mode_arg="auto") == "long_short_neutral"

    day0 = 1_704_067_200_000
    n = 90
    rng = np.random.default_rng(19)
    mkt_dfs = {
        f"COIN{i}USDT": _make_ohlcv_df(
            day0, n, closes=100.0 * np.exp(np.cumsum(rng.normal(-0.002 * (i + 1), 0.02, size=n))), quote_vol=float((10 - i) * 1e7)
        )
        for i in range(5)
    }
    res_short = run_cross_sectional_kernel(
        mkt_dfs,
        params=xs_short_spec["kernel_params"]["cross_sectional_rotational"],
        mode="long_short_neutral",
    )
    assert len(res_short["sim_trades"]) > 0
    assert all(t["direction"] == "SHORT" for t in res_short["sim_trades"])

    # CLI lockbox freeze auto-finds rep_dev/replication_report.json & pins mode + exec_tf; conflicting CLI fails code 2
    mkt_dir = tmp_path / "mkt"
    _write_market_dir(mkt_dir, mkt_dfs)
    pkg = tmp_path / "pkg"
    write_text_spec_package(pkg, xs_short_spec)
    rc_dev = cli_main(["replicate", str(pkg), "--market-dir", str(mkt_dir), "-o", str(pkg / "rep_dev"), "--eval-tag", "DEV"])
    assert rc_dev == 0
    assert (pkg / "report.html").exists()

    rc_frz = cli_main(["lockbox", "freeze", str(pkg), "--allow-underpowered-research-freeze", "--virgin-start-utc", "2024-03-01T00:00:00Z"])
    assert rc_frz == 0
    fdoc = json.loads((pkg / "lockbox_freeze.json").read_text(encoding="utf-8"))
    assert fdoc["mode"] == "long_short_neutral"
    assert fdoc["exec_tf"] == "1d"

    # Conflicting --mode or --exec-tf on VIRGIN_LOCKBOX must exit code 2
    assert (
        cli_main(
            [
                "replicate",
                str(pkg),
                "--market-dir",
                str(mkt_dir),
                "--mode",
                "long_only",
                "--eval-tag",
                "VIRGIN_LOCKBOX",
                "-o",
                str(pkg / "rep_v_bad1"),
            ]
        )
        == 2
    )
    assert (
        cli_main(
            [
                "replicate",
                str(pkg),
                "--market-dir",
                str(mkt_dir),
                "--exec-tf",
                "4h",
                "--eval-tag",
                "VIRGIN_LOCKBOX",
                "-o",
                str(pkg / "rep_v_bad2"),
            ]
        )
        == 2
    )


# ---------------------------------------------------------------------------
# 5. Standalone fetch-market + spot/, Unified TrialLedger, batch-dsr, Whitelist
# ---------------------------------------------------------------------------


def test_v070_standalone_fetch_market_and_real_spot_basis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    day0 = 1_704_067_200_000
    n = 80
    perp_df = _make_ohlcv_df(day0, n, bar_ms=3_600_000, closes=np.full(n, 100.0), funding_rate=0.0, spread_pct=0.02).drop(
        columns=["funding_rate"]
    )
    spot_df = perp_df.copy()
    spot_df["low"] = spot_df["close"] * 0.94  # Real basis widening stress on spot_low vs perp_high

    monkeypatch.setattr(
        "rea_quant.ingest.market_data._fetch_binance_um_klines_rest",
        lambda sym, tf, s, e, **kw: perp_df.copy(),
    )
    monkeypatch.setattr(
        "rea_quant.ingest.market_data._fetch_binance_spot_klines_rest",
        lambda sym, tf, s, e, **kw: spot_df.copy(),
    )
    monkeypatch.setattr(
        "rea_quant.ingest.market_data._fetch_binance_um_funding_rest",
        lambda sym, s, e, **kw: pd.DataFrame(
            {"funding_time_ms": perp_df["ts_ms"].iloc[::8].to_numpy(), "funding_rate": np.full(len(perp_df[::8]), 0.0005)}
        ),
    )

    out_mkt = tmp_path / "standalone_mkt"
    r1 = fetch_market_data_standalone(
        out_dir=out_mkt,
        symbols=["BTCUSDT"],
        since="2024-01-01T00:00:00Z",
        until="2024-01-10T00:00:00Z",
        tf="1h",
        benchmark=None,
        include_funding=True,
        include_spot=True,
        pre_window_days=5,
        sleep_sec=0.0,
    )
    assert r1["fetched"] == 1
    assert (out_mkt / "BTCUSDT.csv.gz").exists()
    assert (out_mkt / "spot" / "BTCUSDT.csv.gz").exists()

    # --skip-existing skips already-fetched symbol
    r2 = fetch_market_data_standalone(
        out_dir=out_mkt,
        symbols=["BTCUSDT"],
        since="2024-01-01T00:00:00Z",
        until="2024-01-10T00:00:00Z",
        tf="1h",
        benchmark=None,
        include_funding=True,
        include_spot=True,
        skip_existing=True,
        sleep_sec=0.0,
    )
    assert r2["skipped"] == 1 and r2["fetched"] == 0

    # load_local_market_context merges spot_open/high/low/close -> funding_carry captures real basis MDD & no proxy warning
    ctx = load_local_market_context(out_mkt, enforce_manifest_cutoff=False)
    assert "spot_low" in ctx["ohlcv"]["BTCUSDT"].columns
    fc_res = run_funding_carry_kernel(
        ctx["ohlcv"],
        params={"entry_ann_funding_pct": 5.0, "exit_ann_funding_pct": -5.0, "lookback_bars": 8, "min_hold_bars": 8},
        funding_map=ctx["funding"],
    )
    assert "SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED" not in fc_res["warnings"]
    assert fc_res["headline"]["peak_intraday_mdd_pct"] < -1.0


def test_v070_trial_ledger_flock_split_hac_mintrl_and_batch_dsr(tmp_path: Path) -> None:
    tl = TrialLedger(tmp_path / "trial_ledger.jsonl")
    errs: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            tl.append(
                trial_name=f"t_{idx}",
                rule_family="asymmetric_cta",
                split="dev" if idx % 2 == 0 else "virgin_lockbox",
                T=120,
                sr_native=0.05 + idx * 0.002,
                daily_returns={f"2024-01-{d:02d}": 0.001 * ((idx + d) % 5 - 2) for d in range(1, 21)},
            )
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errs
    assert tl.verify_hash_chain()
    assert len(tl.read_all(split="dev")) == 5
    assert len(tl.read_all(split="virgin")) == 5

    # HAC-MinTRL with positive autocorrelation > IID MinTRL + min_roundtrips guard
    rng = np.random.default_rng(123)
    eps = rng.normal(0.002, 0.01, size=250)
    ar_r = np.zeros(250)
    for i in range(1, 250):
        ar_r[i] = 0.55 * ar_r[i - 1] + eps[i]
    d_low_rt = compute_dsr_and_mintrl(ar_r, rf_annual_pct=4.0, closed_roundtrips=3, min_roundtrips=10)
    assert d_low_rt["insufficient_trades_guard"] is True
    assert d_low_rt["underpowered_track_record"] is True
    assert d_low_rt["min_trl_hac_periods"] >= d_low_rt["min_trl_iid_periods"]

    # batch-dsr across 5 strategies including 1 degenerate near-zero-vol negative outlier (must NOT explode SR*)
    audit_root = tmp_path / "audit"
    dates = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC").strftime("%Y-%m-%d").tolist()
    batch_specs = [
        ("01_alpha", 0.0010, 0.012),
        ("02_beta", 0.0005, 0.012),
        ("03_flat", 0.0001, 0.012),
        ("04_loser", -0.0005, 0.012),
        ("05_zero_vol_proxy", 0.00001, 0.00005),  # Excess SR ~ -38 ann outlier
    ]
    for s_i, (slug, drift, vol) in enumerate(batch_specs):
        sdir = audit_root / slug / "rep_dev"
        sdir.mkdir(parents=True, exist_ok=True)
        r = np.random.default_rng(50 + s_i).normal(drift, vol, size=120)
        eq = 10_000.0 * np.cumprod(1.0 + r)
        pd.DataFrame({"date_utc": dates, "mtm_equity": eq, "daily_mtm_ret": r, "is_warmup": False}).to_csv(
            sdir / "daily_mtm_equity.csv", index=False
        )
        (sdir / "replication_report.json").write_text(
            json.dumps({"kernel": "asymmetric_cta", "headline": {"closed_roundtrips": 25}}), encoding="utf-8"
        )
    rc_b = cli_main(["batch-dsr", str(audit_root), "--split", "dev", "--rf-annual-pct", "4.0"])
    assert rc_b == 0
    bdoc = json.loads((audit_root / "batch_dsr.json").read_text(encoding="utf-8"))
    assert bdoc["n_strategies"] == 5
    assert bdoc["n_raw"] >= 5
    assert 1.0 <= bdoc["n_eff_corr"] <= bdoc["n_raw"]
    assert bdoc["sr_star_ann_n_raw"] >= bdoc["sr_star_ann_n_eff_corr"] > 0.0
    assert bdoc["sr_star_ann_n_eff_corr"] < 5.0  # Outlier must not blow up SR*


def test_v070_param_whitelist_strict_feasibility_and_barrier_separation(tmp_path: Path) -> None:
    # Misspelled kernel_params key rejected
    with pytest.raises(ValueError, match="Unknown or misspelled"):
        validate_kernel_params("asymmetric_cta", {"entr_lookback": 20})

    # write_text_spec_package refuses missing feasibility (no silent GREEN default)
    no_feas = _base_text_spec()
    del no_feas["feasibility"]
    with pytest.raises(ValueError, match="refusing to silently default to GREEN"):
        write_text_spec_package(tmp_path / "no_feas", no_feas)

    # UNSUPPORTED_KERNEL_PRIMITIVE alone cannot be classified RED/HIGH_INSTITUTIONAL_BARRIER
    bad_red = _base_text_spec(traffic_light="RED", barrier_codes=["UNSUPPORTED_KERNEL_PRIMITIVE"])
    with pytest.raises(ValueError, match="tool-primitive boundary"):
        write_text_spec_package(tmp_path / "bad_red", bad_red)

    # YELLOW with UNSUPPORTED_KERNEL_PRIMITIVE is valid
    ok_yellow = _base_text_spec(traffic_light="YELLOW", barrier_codes=["UNSUPPORTED_KERNEL_PRIMITIVE"])
    write_text_spec_package(tmp_path / "ok_yellow", ok_yellow)
    assert validate_strategy_package(tmp_path / "ok_yellow")["ok"] is True


# ---------------------------------------------------------------------------
# 6. 3 New Minimal OHLCV Primitives: Strict Shift(1) Zero-Lookahead Proofs
# ---------------------------------------------------------------------------


def test_v070_three_new_primitives_zero_lookahead() -> None:
    day0 = 1_704_067_200_000
    n = 120
    t = np.arange(n, dtype=float)
    closes = 100.0 + 25.0 * np.sin(t / 8.0)
    df = _make_ohlcv_df(day0, n, closes=closes, spread_pct=0.005)
    t0 = 70
    df_mut = df.copy()
    df_mut.loc[t0:, ["open", "high", "low", "close"]] *= 2.5

    # Primitive 1: adx_14 strictly causal shift(1)
    adx_raw = compute_wilder_adx(df["high"], df["low"], df["close"], 14)
    assert np.isfinite(adx_raw.iloc[-1]) and 0.0 <= float(adx_raw.iloc[-1]) <= 100.0
    f1 = build_kernel_symbol_features(df, "BTCUSDT", None, [], {}, [])
    f2 = build_kernel_symbol_features(df_mut, "BTCUSDT", None, [], {}, [])
    # Bar t0's lagged adx_14 uses ONLY <= t0 - 1, so [:t0+1] must match bit-for-bit!
    np.testing.assert_allclose(f1["adx_14"].iloc[: t0 + 1].to_numpy(), f2["adx_14"].iloc[: t0 + 1].to_numpy(), equal_nan=True)

    # Primitive 2: donchian_exit with custom exit_lookback strictly causal shift(1)/shift(2)
    ex_l1, ex_s1 = compute_cta_exit_signals(df, exit_primitive="donchian_exit", exit_lookback=10)
    ex_l2, ex_s2 = compute_cta_exit_signals(df_mut, exit_primitive="donchian_exit", exit_lookback=10)
    assert ex_l1.any() and ex_s1.any()
    np.testing.assert_array_equal(ex_l1[: t0 + 1], ex_l2[: t0 + 1])
    np.testing.assert_array_equal(ex_s1[: t0 + 1], ex_s2[: t0 + 1])

    # Primitive 3: atr_tp_mult fires causal ATR take-profit while honoring stop-first
    up_closes = np.concatenate([np.full(25, 100.0), np.linspace(105.0, 145.0, 25)])
    df_tp = _make_ohlcv_df(day0, 50, closes=up_closes, spread_pct=0.005)
    res_tp = run_asymmetric_cta_kernel(
        {"BTCUSDT": df_tp},
        params={
            "entry_primitive": "donchian_breakout",
            "entry_lookback": 10,
            "init_sl_atr": 3.0,
            "atr_tp_mult": 1.5,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "directions": ["LONG"],
            "entry_filters": [{"feature": "adx_14", "op": ">=", "threshold": 5.0, "direction": "LONG"}],
        },
    )
    assert any(t["exit_reason"] in ("take_profit", "take_profit_entrybar") for t in res_tp["sim_trades"])


# ---------------------------------------------------------------------------
# 7. Zero-CDN Offline HTML Report, 4000+ Trades, RED Stop-Gate, Leaderboard & XSS
# ---------------------------------------------------------------------------


def test_v070_html_leaderboard_zero_cdn_4000_trades_gated_and_xss(tmp_path: Path) -> None:
    audit = tmp_path / "audit_ui"
    xss_payload = "</script><script>alert(1)</script><img src=x onerror=alert(1)>"

    # 1. Replicated strategy with 4,050 trades + XSS in title/rules
    s_ok = audit / "01_surv_strategy"
    spec_ok = _base_text_spec(name="01_surv_strategy")
    spec_ok["source_meta"]["title"] = f"Turtle {xss_payload}"
    spec_ok["rule_provenance"]["explicit_rules"] = [f"Buy when {xss_payload}"]
    write_text_spec_package(s_ok, spec_ok)
    (s_ok / "rep_dev").mkdir(parents=True)
    dates = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC").strftime("%Y-%m-%d").tolist()
    pd.DataFrame(
        {
            "date_utc": dates,
            "mtm_equity": np.linspace(10_000.0, 14_500.0, 100),
            "daily_mtm_ret": np.full(100, 0.0037),
            "active_positions_count": np.ones(100, dtype=int),
            "gross_exposure_pct": np.full(100, 80.0),
            "cash_regime_on": np.zeros(100, dtype=bool),
            "is_warmup": [i < 5 for i in range(100)],
            "btc_benchmark_daily_ret": np.full(100, 0.001),
        }
    ).to_csv(s_ok / "rep_dev" / "daily_mtm_equity.csv", index=False)
    many_trades = [
        {
            "symbol": "BTCUSDT",
            "direction": "LONG",
            "open_ts_ms": 1_704_067_200_000 + i * 3_600_000,
            "close_ts_ms": 1_704_067_200_000 + (i + 1) * 3_600_000,
            "entry_px": 100.0,
            "exit_px": 101.0,
            "notional_usd": 1000.0,
            "gross_pnl_usd": 10.0,
            "fee_usd": 1.0,
            "funding_usd": 0.0,
            "net_pnl_usd": 9.0,
            "mae_pct": 0.5,
            "exit_reason": "take_profit",
        }
        for i in range(4050)
    ]
    (s_ok / "rep_dev" / "sim_trades.json").write_text(json.dumps(many_trades), encoding="utf-8")
    (s_ok / "rep_dev" / "replication_report.json").write_text(
        json.dumps(
            {
                "eval_tag": "DEV",
                "kernel": "asymmetric_cta",
                "exec_tf": "1d",
                "mode": "long_only",
                "window": {"calendar_days": 100, "effective_eval_days": 95},
                "headline": {"roi_pct": 45.0, "peak_intraday_mdd_pct": -6.0, "realized_mdd_pct": -4.0, "trades_count": 4050},
                "dsr": {"n_raw": 1, "n_eff_corr": 1.0, "dsr_conservative_n_eff_corr": 0.99},
                "warnings": ["WARMUP_EATS_EVAL_WINDOW"],
            }
        ),
        encoding="utf-8",
    )

    # 2. RED gated strategy (must NEVER render eqCanvas fake chart)
    s_red = audit / "02_red_options_gate"
    spec_red = _base_text_spec(
        name="02_red_options_gate",
        traffic_light="RED",
        barrier_codes=["OPTIONS_SURFACE_DATA_BARRIER"],
    )
    spec_red["feasibility"]["rationale"] = f"Options IV barrier {xss_payload}"
    write_text_spec_package(s_red, spec_red)

    # Render leaderboard + all child reports via CLI
    rc = cli_main(["report", str(audit), "--leaderboard", "--rf-pct", "4.0"])
    assert rc == 0
    lb_html = (audit / "leaderboard.html").read_text(encoding="utf-8")
    ok_html = (s_ok / "report.html").read_text(encoding="utf-8")
    red_html = (s_red / "report.html").read_text(encoding="utf-8")

    # Zero CDN dependencies
    for doc in (lb_html, ok_html, red_html):
        assert "https://cdn" not in doc.lower()
        assert "<script src=" not in doc.lower()
        assert '<link rel="stylesheet" href="http' not in doc.lower()
        # Strict XSS escaping: raw payload must never appear unescaped!
        assert "</script><script>alert(1)</script>" not in doc
        assert "<img src=x onerror=alert(1)>" not in doc

    # 4,050 trades preserved with zero truncation
    v_ok = load_strategy_view(s_ok)
    assert v_ok["trades"]["total"] == 4050
    assert "4050" in ok_html
    assert 'id="eqCanvas"' in ok_html

    # RED gated strategy shows Stop-Gate card with exact barrier code and ZERO eqCanvas
    assert "OPTIONS_SURFACE_DATA_BARRIER" in red_html
    assert 'id="eqCanvas"' not in red_html
    assert "绝不绘制假净值曲线" in red_html

    # Share card renders cleanly for both replicated and gated views
    assert "<svg" in render_view_card_svg(v_ok)
    assert "HONEST STOP-GATE CARD" in render_view_card_svg(load_strategy_view(s_red))

    # Leaderboard links, funnel, plain-Chinese labels & interactive glossary popovers
    assert "./01_surv_strategy/report.html" in lb_html
    assert "./02_red_options_gate/report.html" in lb_html
    assert 'onclick="openDrawer(this.dataset.slug)"' in lb_html
    assert "openTermPop(" in lb_html and "openGlossary()" in lb_html
    assert "趋势 / 择时" in lb_html
    assert "openTermPop(" in ok_html and "openGlossary()" in ok_html


def test_v070_version_and_skill_sync_consistency() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert rea_quant.__version__ == "0.7.0"
    assert 'version = "0.7.0"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    for p in (
        repo_root / ".claude-plugin" / "plugin.json",
        repo_root / ".codex-plugin" / "plugin.json",
        repo_root / ".cursor-plugin" / "plugin.json",
    ):
        if p.exists():
            assert json.loads(p.read_text(encoding="utf-8")).get("version") == "0.7.0"
    skill_path = repo_root / "skills" / "rea-quant" / "SKILL.md"
    skill_bytes = skill_path.read_bytes()
    skill_text = skill_bytes.decode("utf-8")
    assert 'version: "0.7.0"' in skill_text
    assert len(skill_text.splitlines()) < 110
    assert len(skill_bytes) < 8192
    assert "report.html" in skill_text and "leaderboard.html" in skill_text


def test_v070_audit_edge_cases_regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Warmup derivation honors `donchian_bars` alias & independent XS `vol_lookback_days`
    assert (
        compute_required_warmup_bars(
            {"kernel_params": {"asymmetric_cta": {"entry_primitive": "donchian_breakout", "donchian_bars": 55}}},
            "asymmetric_cta",
            86_400.0,
        )
        == 57
    )
    assert (
        compute_required_warmup_bars(
            {"kernel_params": {"cross_sectional_rotational": {"factor": "ret_7d", "min_history_days": 10, "vol_lookback_days": 25}}},
            "cross_sectional_rotational",
            86_400.0,
        )
        == 27
    )

    # 2. lockbox freeze never freezes invalid "multi" exec_tf, rejects missing explicit --replication-report,
    #    and accepts a directory for --replication-report while honoring explicit --exec-tf for tier checks
    d_multi = tmp_path / "pkg_multi"
    write_text_spec_package(d_multi, _base_text_spec(name="multi_tf_spec", timeframe="multi"))
    assert cli_main(["lockbox", "freeze", str(d_multi), "--replication-report", str(d_multi / "missing.json")]) == 2
    assert cli_main(["lockbox", "freeze", str(d_multi), "--allow-underpowered-research-freeze"]) == 0
    fdoc_m = json.loads((d_multi / "lockbox_freeze.json").read_text(encoding="utf-8"))
    assert "exec_tf" not in fdoc_m

    d_auto = tmp_path / "pkg_auto_tf"
    write_text_spec_package(d_auto, _base_text_spec(name="auto_tf_spec", timeframe="1d"))
    (d_auto / "rep_dev").mkdir()
    (d_auto / "rep_dev" / "replication_report.json").write_text(
        json.dumps(
            {
                "exec_tf": "auto",
                "mode": "long_only",
                "window": {"effective_eval_days": 90},
                "headline": {"roi_pct": 18.0, "peak_intraday_mdd_pct": -8.0, "ann_vol_pct": 16.0, "closed_roundtrips": 35},
                "dsr": {"underpowered_track_record": False},
                "quarterly_stability": [{"quarter": "2024Q1", "days": 90, "roi_pct": 18.0}],
            }
        ),
        encoding="utf-8",
    )
    # 90d fails 1d tier (365d min), but passing --exec-tf 15m (60d min) passes governance and freezes exec_tf="15m"!
    assert cli_main(["lockbox", "freeze", str(d_auto), "--replication-report", str(d_auto / "rep_dev")]) == 2
    assert cli_main(["lockbox", "freeze", str(d_auto), "--replication-report", str(d_auto / "rep_dev"), "--exec-tf", "15m"]) == 0
    assert json.loads((d_auto / "lockbox_freeze.json").read_text(encoding="utf-8"))["exec_tf"] == "15m"

    # 3. batch-dsr resists degenerate near-zero-vol outliers even when n=3 OR MAD==0 (majority flat cash)
    dates = pd.date_range("2024-01-01", periods=120, freq="D", tz="UTC").strftime("%Y-%m-%d").tolist()
    audit_n3 = tmp_path / "audit_n3"
    for idx, (sl, dr, vol) in enumerate([("01_a", 0.001, 0.015), ("02_b", 0.0004, 0.015), ("03_proxy", 0.00001, 0.00005)]):
        p = audit_n3 / sl / "rep_dev"
        p.mkdir(parents=True)
        r = np.random.default_rng(100 + idx).normal(dr, vol, size=120)
        pd.DataFrame({"date_utc": dates, "mtm_equity": 10_000.0 * np.cumprod(1.0 + r), "daily_mtm_ret": r}).to_csv(
            p / "daily_mtm_equity.csv", index=False
        )
    b3 = compute_batch_dsr(audit_n3, split="dev", rf_annual_pct=4.0, write_json=False)
    assert b3["sr_star_ann_n_eff_corr"] < 4.0 and b3["sr_star_ann_n_raw"] < 4.0

    audit_mad0 = tmp_path / "audit_mad0"
    for idx, (sl, dr, vol) in enumerate(
        [
            ("01_cash", 0.0, 0.0),
            ("02_cash", 0.0, 0.0),
            ("03_cash", 0.0, 0.0),
            ("04_cash", 0.0, 0.0),
            ("05_alpha", 0.001, 0.015),
            ("06_proxy", 0.00001, 0.00005),
        ]
    ):
        p = audit_mad0 / sl / "rep_dev"
        p.mkdir(parents=True)
        r = np.zeros(120) if vol == 0.0 else np.random.default_rng(200 + idx).normal(dr, vol, size=120)
        pd.DataFrame({"date_utc": dates, "mtm_equity": 10_000.0 * np.cumprod(1.0 + r), "daily_mtm_ret": r}).to_csv(
            p / "daily_mtm_equity.csv", index=False
        )
    bm0 = compute_batch_dsr(audit_mad0, split="dev", rf_annual_pct=4.0, write_json=False)
    assert bm0["sr_star_ann_n_eff_corr"] < 4.0 and bm0["sr_star_ann_n_raw"] < 4.0

    # 4. --skip-existing reuses existing primary perp OHLCV when backfilling --include-spot,
    #    and _attach_spot causally resamples finer 1h spot bars onto coarser 1d primary OHLCV
    day0 = 1_704_067_200_000
    perp_1d = _make_ohlcv_df(day0, 10, bar_ms=86_400_000, closes=np.full(10, 100.0)).drop(columns=["funding_rate"])
    spot_1h = _make_ohlcv_df(day0, 240, bar_ms=3_600_000, closes=np.full(240, 100.0)).drop(columns=["funding_rate"])
    spot_1h.loc[15, "low"] = 92.0  # Intraday dip inside day 0 hour 15 (must survive 1h -> 1d resample!)
    mkt_bf = tmp_path / "mkt_backfill"
    mkt_bf.mkdir()
    perp_1d.to_csv(mkt_bf / "BTCUSDT.csv.gz", index=False, compression="gzip")

    um_calls = {"n": 0}

    def _fail_if_um_called(*a: Any, **kw: Any) -> pd.DataFrame:
        um_calls["n"] += 1
        return perp_1d.copy()

    monkeypatch.setattr("rea_quant.ingest.market_data._fetch_binance_um_klines_rest", _fail_if_um_called)
    monkeypatch.setattr("rea_quant.ingest.market_data._fetch_binance_spot_klines_rest", lambda *a, **kw: spot_1h.copy())
    fetch_market_data_standalone(
        out_dir=mkt_bf,
        symbols=["BTCUSDT"],
        since=day0,
        until=day0 + 10 * 86_400_000,
        tf="1d",
        benchmark=None,
        include_spot=True,
        skip_existing=True,
        sleep_sec=0.0,
    )
    assert um_calls["n"] == 0
    ctx_bf = load_local_market_context(mkt_bf, enforce_manifest_cutoff=False)
    assert float(ctx_bf["ohlcv"]["BTCUSDT"]["spot_low"].iloc[0]) == pytest.approx(92.0, abs=1e-6)

    # 5. Ledger Mode `demo` + `rea-quant report` preserves KPIs, equity curve & trade tape (no SPEC_ONLY wipe)
    d_demo = tmp_path / "demo_mb"
    assert cli_main(["demo", "--archetype", "momentum_breakout", "-o", str(d_demo)]) == 0
    assert cli_main(["report", str(d_demo)]) == 0
    v_demo = load_strategy_view(d_demo)
    assert v_demo["status"]["verdict"] == "LEDGER_DISSECTED"
    assert v_demo["dev"]["headline"]["excess_cagr_pct"] is not None
    assert v_demo["dev"]["headline"]["calmar_excess"] is not None
    assert v_demo["trades"]["total"] > 0
    assert v_demo["series"]["dev"] is not None
    demo_html = (d_demo / "report.html").read_text(encoding="utf-8")
    assert "仅规格书" not in demo_html
    assert "实盘取证" in demo_html
