"""Comprehensive v0.3.x unit, regression & anti-lookahead red-team tests (all 32 mandatory + v0.3.3 cases)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rea_quant.cli import main as cli_main
from rea_quant.forensics import compute_feasibility_and_barriers
from rea_quant.forensics.changepoint import detect_structural_changepoint
from rea_quant.ingest import (
    build_causal_universe_mask,
    load_ledger,
    load_local_market_dir,
    validate_causal_universe,
)
from rea_quant.ingest.market_data import build_causal_universe_panel
from rea_quant.ingest.reconstruct import reconstruct_equity_rollback
from rea_quant.pipeline import dissect_bundle
from rea_quant.protocol import validate_strategy_package
from rea_quant.reverse import (
    TrialLedger,
    compute_dual_bound_dsr,
    freeze_virgin_lockbox,
    run_gap_diagnosis,
    run_observability_ceiling,
    run_replication,
    validate_lockbox_freeze_governance,
)
from rea_quant.reverse.exit_tournament import _select_cta_entry_primitive, synthesize_faithful_vs_hardened_spec
from rea_quant.reverse.gap_diagnosis import (
    VirginLockboxBarrierError,
    _build_orthogonality_loso_shortlist,
    audit_cash_regime_switch,
    audit_xs_selection,
)
from rea_quant.reverse.kernels import compute_causal_cash_regime_map, validate_entry_filters
from rea_quant.reverse.kernels.asymmetric_cta import run_asymmetric_cta_kernel
from rea_quant.reverse.kernels.cross_sectional import compute_causal_xs_factor_panel, run_cross_sectional_kernel
from rea_quant.reverse.kernels.passive_wick_ladder import run_passive_wick_ladder_kernel
from rea_quant.reverse.observability import build_causal_features
from rea_quant.reverse.replicate import ReplicationGovernanceError, _extract_kernel_params
from rea_quant.schema import CanonicalPosition, EquityPoint, LedgerBundle


def _make_ohlcv(
    start_ms: int,
    n: int,
    step_ms: int,
    base_px: float = 100.0,
    drift: float = 0.0,
    vol: float = 0.005,
    quote_vol: float = 1_000_000.0,
    seed: int = 1,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, size=n)
    c = base_px * np.exp(np.cumsum(rets))
    o = np.roll(c, 1)
    o[0] = base_px
    h = np.maximum(o, c) * (1.0 + vol * 0.6)
    l = np.minimum(o, c) * (1.0 - vol * 0.6)
    qv = rng.uniform(quote_vol * 0.8, quote_vol * 1.2, size=n)
    v = qv / np.maximum(c, 1e-6)
    return pd.DataFrame(
        {
            "ts_ms": start_ms + np.arange(n, dtype=np.int64) * step_ms,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": v,
            "quote_volume": qv,
        }
    )


def _make_pos(
    idx: int,
    symbol: str,
    direction: str,
    open_ts_ms: int,
    close_ts_ms: int,
    notional_usd: float = 1000.0,
    entry_px: float = 100.0,
    net_pnl: float = 10.0,
    leverage: float | None = None,
) -> CanonicalPosition:
    qty = notional_usd / max(entry_px, 1e-9)
    sdir = 1 if direction == "LONG" else -1
    exit_px = max(1e-6, entry_px + sdir * (net_pnl / max(qty, 1e-9)))
    return CanonicalPosition(
        round_trip_id=f"rt_{idx}",
        venue="test",
        account_id="acc",
        asset_class="crypto_perp",
        canonical_symbol=symbol,
        raw_symbol=symbol,
        direction=direction,
        status="CLOSED",
        open_ts_ms=open_ts_ms,
        close_ts_ms=close_ts_ms,
        hold_duration_sec=max(0.0, (close_ts_ms - open_ts_ms) / 1000.0),
        entry_order_count=1,
        exit_order_count=1,
        raw_fill_count=2,
        max_qty=qty,
        total_entry_qty=qty,
        total_exit_qty=qty,
        avg_entry_price=entry_px,
        initial_entry_price=entry_px,
        avg_exit_price=exit_px,
        peak_notional_usd=notional_usd,
        gross_pnl_quote=net_pnl,
        net_pnl_quote=net_pnl,
        return_pct_unlev=net_pnl / max(notional_usd, 1e-9),
        leverage=leverage,
    )


# 1. Exact O(N*D) Multivariate BIC Changepoint locates non-midpoint break (70%)
def test_changepoint_locates_non_midpoint_break():
    rng = np.random.default_rng(101)
    t0 = 1_760_000_000_000
    syms_a = [f"A{k}USDT" for k in range(6)]
    syms_b = [f"B{k}USDT" for k in range(6)]
    positions = []
    for i in range(300):
        ot = t0 + i * 3_600_000
        if i < 210:
            sym = syms_a[i % len(syms_a)]
            direction = "LONG" if rng.random() < 0.85 else "SHORT"
            ntl = float(rng.uniform(800, 1200))
            hold_ms = int(rng.uniform(300, 900) * 1000)
        else:
            sym = syms_b[i % len(syms_b)]
            direction = "SHORT" if rng.random() < 0.85 else "LONG"
            ntl = float(rng.uniform(5000, 7000))
            hold_ms = int(rng.uniform(14400, 28800) * 1000)
        positions.append(_make_pos(i, sym, direction, ot, ot + hold_ms, notional_usd=ntl, net_pnl=10.0))

    res = detect_structural_changepoint(positions)
    assert res["detected"] is True
    assert abs(res["optimal_break_idx"] - 210) <= 5
    assert res["variance_explained"] > 1.5 * res["midpoint_variance_explained"]
    assert res["universe_jaccard"] <= 0.1


# 2. Zero PnL-peeking changepoint test
def test_changepoint_zero_pnl_peeking():
    rng = np.random.default_rng(202)
    t0 = 1_760_000_000_000
    syms = [f"S{k}USDT" for k in range(8)]
    positions = []
    for i in range(300):
        ot = t0 + i * 3_600_000
        sym = syms[i % len(syms)]
        direction = "LONG" if i % 2 == 0 else "SHORT"
        ntl = float(rng.uniform(950, 1050))
        hold_ms = 3_600_000 + int(rng.integers(-60_000, 60_000))
        # Sudden 10x PnL lucky streak at index 180 while structural behavior stays identical!
        pnl = 500.0 if i >= 180 else 50.0
        positions.append(_make_pos(i, sym, direction, ot, ot + hold_ms, notional_usd=ntl, net_pnl=pnl))

    res = detect_structural_changepoint(positions)
    assert res["detected"] is False


# 3. Half-open slicing preserves pre-since warmup bars and strictly truncates future market bars >= until
def test_load_ledger_slice_preserves_warmup_and_truncates_future(tmp_path: Path):
    ldir = tmp_path / "ledger"
    mdir = ldir / "market"
    mdir.mkdir(parents=True)
    t0 = 1_770_000_000_000
    step = 3_600_000
    df = _make_ohlcv(t0, 200, step, base_px=100.0, seed=3)
    df.to_csv(mdir / "BTCUSDT.csv.gz", index=False, compression="gzip")

    t1 = t0 + 50 * step
    t2 = t0 + 130 * step
    pos_json = []
    for k in range(18):
        ot = t0 + (10 + k * 10) * step
        pos_json.append(
            {
                "positionId": f"p{k}",
                "symbol": "BTCUSDT",
                "side": "Long",
                "opened": ot,
                "closed": ot + 2 * step,
                "avgCost": 100.0,
                "avgClosePrice": 102.0,
                "closingPnl": 20.0,
                "maxOpenInterest": 10.0,
                "closedVolume": 10.0,
                "status": "Closed",
            }
        )
    (ldir / "positions.json").write_text(json.dumps(pos_json), encoding="utf-8")

    sliced = load_ledger(ldir, since=t1, until=t2)
    assert sliced.positions
    assert all(t1 <= p.open_ts_ms < t2 for p in sliced.positions)
    m_ts = sliced.market_ohlcv["BTCUSDT"]["ts_ms"].to_numpy()
    assert (m_ts < t1).any(), "Pre-since warmup bars must be preserved!"
    assert (m_ts < t2).all(), "All market bars >= until_ms must be strictly dropped!"


# 4. MTF causal join forming-bar canary
def test_mtf_causal_join_forming_bar_canary():
    # Align cleanly to UTC midnight 00:00
    t0 = 1_767_225_600_000  # 2026-01-01T00:00:00Z
    df_1h = _make_ohlcv(t0, 24 * 40, 3_600_000, base_px=100.0, seed=4)
    df_4h = _make_ohlcv(t0, 6 * 40, 14_400_000, base_px=100.0, seed=5)
    df_1d = _make_ohlcv(t0, 40, 86_400_000, base_px=100.0, seed=6)

    # Pick a mid-day, mid-4h timestamp: day 30, 06:00 UTC (forming 4h bar is [04:00, 08:00), forming 1d bar is [00:00, 24:00))
    target_ts = t0 + 30 * 86_400_000 + 6 * 3_600_000
    base_feats = build_causal_features(df_1h, mtf_dfs={"4h": df_4h, "1d": df_1d})
    row_base = base_feats.loc[base_feats["ts_ms"] == target_ts].iloc[0]

    # Mutate forming 4h bar [04:00, 08:00) and forming 1d bar [00:00, 24:00) AND all subsequent bars by +1000%!
    df_4h_mut = df_4h.copy()
    forming_4h_ts = t0 + 30 * 86_400_000 + 4 * 3_600_000
    df_4h_mut.loc[df_4h_mut["ts_ms"] >= forming_4h_ts, ["open", "high", "low", "close"]] *= 11.0

    df_1d_mut = df_1d.copy()
    forming_1d_ts = t0 + 30 * 86_400_000
    df_1d_mut.loc[df_1d_mut["ts_ms"] >= forming_1d_ts, ["open", "high", "low", "close"]] *= 11.0

    mut_feats = build_causal_features(df_1h, mtf_dfs={"4h": df_4h_mut, "1d": df_1d_mut})
    row_mut = mut_feats.loc[mut_feats["ts_ms"] == target_ts].iloc[0]

    htf_cols = [c for c in base_feats.columns if c.startswith("htf_")]
    assert len(htf_cols) >= 8
    for col in htf_cols:
        assert np.isfinite(row_base[col]), f"Expected finite HTF value for {col}"
        assert row_base[col] == row_mut[col], f"Forming-bar lookahead leak detected in {col}!"


# 5. 1m funding ffill without future leak
def test_1m_funding_ffill_no_future_leak():
    t0 = 1_767_225_600_000  # 00:00 UTC
    n = 12 * 60 + 10  # 12h 10m of 1m bars
    df_1m = _make_ohlcv(t0, n, 60_000, base_px=50.0, seed=7)
    fr = np.zeros(n, dtype=float)
    fr[0] = -0.002       # 00:00
    fr[240] = 0.005      # 04:00
    fr[480] = 0.001      # 08:00
    df_1m["funding_rate"] = fr

    feats = build_causal_features(df_1m)
    # 02:30 = idx 150, 03:59 = idx 239, 04:01 = idx 241
    assert abs(float(feats.loc[150, "funding_rate_last"]) - (-0.002)) < 1e-12
    assert abs(float(feats.loc[239, "funding_rate_last"]) - (-0.002)) < 1e-12
    assert abs(float(feats.loc[241, "funding_rate_last"]) - 0.005) < 1e-12
    assert abs(float(feats.loc[241, "funding_interval_h"]) - 4.0) < 1e-9

    # Also verify standalone funding_df path
    fdf = pd.DataFrame(
        {
            "funding_time_ms": [t0, t0 + 4 * 3_600_000, t0 + 8 * 3_600_000],
            "funding_rate": [-0.002, 0.005, 0.001],
        }
    )
    feats_sa = build_causal_features(df_1m.drop(columns=["funding_rate"]), funding_df=fdf)
    assert abs(float(feats_sa.loc[150, "funding_rate_last"]) - (-0.002)) < 1e-12
    assert abs(float(feats_sa.loc[239, "funding_rate_last"]) - (-0.002)) < 1e-12
    assert abs(float(feats_sa.loc[240, "funding_rate_last"]) - 0.005) < 1e-12
    assert abs(float(feats_sa.loc[240, "funding_interval_h"]) - 4.0) < 1e-9


# 6. Low-coverage OI (<50% Dev bars) auto-excluded and logged
def test_low_coverage_oi_auto_excluded():
    t0 = 1_767_225_600_000
    n = 600
    df = _make_ohlcv(t0, n, 3_600_000, base_px=100.0, seed=8)
    # Attach OI covering ONLY the last 10% of bars (60 bars)
    oi_df = pd.DataFrame(
        {
            "ts_ms": df["ts_ms"].iloc[-60:].to_numpy(dtype=np.int64),
            "open_interest_usd": np.linspace(1e7, 1.5e7, 60),
        }
    )
    positions = [
        _make_pos(k, "BTCUSDT", "LONG", int(df["ts_ms"].iloc[60 + k * 20]), int(df["ts_ms"].iloc[62 + k * 20]))
        for k in range(24)
    ]
    bundle = LedgerBundle(
        name="oi_low_cov",
        venue="test",
        account_id="acc",
        source_path="src",
        source_sha256="sha",
        positions=positions,
        market_ohlcv={"BTCUSDT": df},
        market_oi={"BTCUSDT": oi_df},
    )
    obs = run_observability_ceiling(bundle)
    excl_names = {r["feature"] for r in obs["excluded_low_coverage_features"]}
    assert "log_oi_usd" in excl_names
    long_top = {r["feature"] for r in (obs["long"].get("top_features") or [])}
    assert "log_oi_usd" not in long_top


# 7. Coarse-bar hold-calibrated purge regression (65-day 1d dataset -> 5 valid folds, purge <= 6.5d)
def test_coarse_bar_hold_calibrated_purge_regression():
    t0 = 1_767_225_600_000
    day_ms = 86_400_000
    # 65-day synthetic 1d dataset across 4 symbols with 60 entries (med_hold = 24h)
    syms = [f"SYM{k}USDT" for k in range(4)]
    mkt = {s: _make_ohlcv(t0, 65, day_ms, base_px=100.0 + k * 10, seed=9 + k) for k, s in enumerate(syms)}
    positions = []
    idx = 0
    for d in range(5, 65):
        if idx < 60:
            sym = syms[d % len(syms)]
            ot = int(mkt[sym]["ts_ms"].iloc[d])
            positions.append(_make_pos(idx, sym, "LONG", ot, ot + day_ms))
            idx += 1
    bundle = LedgerBundle(
        name="coarse_1d",
        venue="test",
        account_id="acc",
        source_path="src",
        source_sha256="sha",
        positions=positions,
        market_ohlcv=mkt,
    )
    obs = run_observability_ceiling(bundle)
    long_res = obs["long"]
    assert long_res["status"] == "OK"
    assert long_res["valid_folds"] == 5
    assert long_res["purge_ms"] <= int(6.5 * day_ms)


# 8. Activity-ramp confounder guard (random entries tripling in second half of drifting market)
def test_activity_ramp_confounder_guard():
    rng = np.random.default_rng(88)
    t0 = 1_767_225_600_000
    n = 3000
    # Smoothly drifting volatility/volume regime across the window
    df = _make_ohlcv(t0, n, 3_600_000, base_px=100.0, drift=0.001, vol=0.005, seed=11)
    # Inject monotonic quote_volume + volatility trend across window so pooled classifier separates 2nd half from 1st half!
    ramp = np.linspace(1.0, 25.0, n)
    df["quote_volume"] = 1_000_000.0 * ramp
    df["volume"] = df["quote_volume"] / df["close"]
    df["high"] = df["close"] * (1.0 + 0.002 * ramp)
    df["low"] = df["close"] * (1.0 - 0.002 * ramp)

    # Completely random entries inside each half, with 5x higher trade rate in second half!
    first_half_bars = rng.choice(np.arange(100, n // 2), size=25, replace=False)
    second_half_bars = rng.choice(np.arange(n // 2 + 50, n - 10), size=125, replace=False)
    entry_bars = sorted(list(first_half_bars) + list(second_half_bars))
    positions = [
        _make_pos(k, "RAMPUSDT", "LONG", int(df["ts_ms"].iloc[b]), int(df["ts_ms"].iloc[b + 1]))
        for k, b in enumerate(entry_bars)
    ]
    bundle = LedgerBundle(
        name="ramp_conf",
        venue="test",
        account_id="acc",
        source_path="src",
        source_sha256="sha",
        positions=positions,
        market_ohlcv={"RAMPUSDT": df},
    )
    obs = run_observability_ceiling(bundle)
    lr = obs["long"]
    assert lr["status"] == "OK"
    assert 0.42 <= lr["mean_fold_roc_auc"] <= 0.58
    assert lr["pooled_roc_auc"] > 0.65
    assert "CONFOUNDED_BY_ACTIVITY_OR_SYMBOL_BASE_RATE" in obs["warnings"]
    assert obs["verdict"] != "OBSERVABLE"


# 9. Sub-bar Nyquist blind spot & 1s exemption + STRATEGY.md unresolved gap (10/10 check)
def test_sub_bar_nyquist_blind_spot_and_1s_exemption(tmp_path: Path):
    t0 = 1_767_225_600_000
    n = 5200
    df = _make_ohlcv(t0, n, 60_000, base_px=100.0, vol=0.003, seed=12)
    # Create strong genuine observable entry signal on 50 spike bars spaced 95m apart (leaving ample flat bars!)
    entry_bars = list(range(120, 4900, 95))[:50]
    for b in entry_bars:
        df.loc[b - 1, "high"] = float(df.loc[b - 1, "close"]) * 1.08
        df.loc[b - 1, "close"] = float(df.loc[b - 1, "open"]) * 1.07
        df.loc[b - 1, "volume"] = float(df.loc[b - 1, "volume"]) * 12.0

    # 40% of trades have 25s holds inside the same 1m bar -> triggers SUB_BAR_EXECUTION_BLIND_SPOT!
    pos_sub = []
    for k, b in enumerate(entry_bars):
        ot = int(df["ts_ms"].iloc[b]) + 5_000
        hold_ms = 25_000 if (k % 5 < 2) else 90_000
        pos_sub.append(_make_pos(k, "SPIKEUSDT", "SHORT", ot, ot + hold_ms, net_pnl=15.0))
    eq = reconstruct_equity_rollback(pos_sub, [], initial_balance_usd=10_000.0)
    b_no1s = LedgerBundle("subbar", "test", "acc", "src", "sha", positions=pos_sub, equity_curve=eq, market_ohlcv={"SPIKEUSDT": df})

    out_dir = tmp_path / "subbar_pkg"
    res_no1s = dissect_bundle(b_no1s, out_dir)
    obs = res_no1s["observability"]
    assert obs["sub_bar_blind_spot"]["triggered"] is True
    assert "SUB_BAR_EXECUTION_BLIND_SPOT" in obs["warnings"]
    assert obs["verdict"] == "OBSERVABLE_ENTRY_SUB_BAR_EXECUTION"
    assert res_no1s["validation"]["ok"], res_no1s["validation"]["errors"]
    assert "SUB_BAR_EXECUTION_BLIND_SPOT" in (out_dir / "STRATEGY.md").read_text(encoding="utf-8")

    # Exemption 1: supplying 1s coverage keeps triggered=False & verdict=OBSERVABLE
    df_1s = _make_ohlcv(t0, 60, 1_000, base_px=100.0, seed=13)
    b_with1s = LedgerBundle(
        "subbar_1s",
        "test",
        "acc",
        "src",
        "sha",
        positions=pos_sub,
        equity_curve=eq,
        market_ohlcv={"SPIKEUSDT": df},
        market_1s={"SPIKEUSDT": df_1s},
    )
    obs_1s = run_observability_ceiling(b_with1s)
    assert obs_1s["sub_bar_blind_spot"]["triggered"] is False
    assert obs_1s["sub_bar_blind_spot"]["has_1s_coverage"] is True
    assert obs_1s["verdict"] == "OBSERVABLE"

    # Exemption 2: 45m holds on 1m bars -> triggered=False & verdict=OBSERVABLE
    pos_45m = [
        _make_pos(k, "SPIKEUSDT", "SHORT", int(df["ts_ms"].iloc[b]), int(df["ts_ms"].iloc[b]) + 45 * 60_000, net_pnl=15.0)
        for k, b in enumerate(entry_bars)
    ]
    b_45m = LedgerBundle("hold45m", "test", "acc", "src", "sha", positions=pos_45m, market_ohlcv={"SPIKEUSDT": df})
    obs_45m = run_observability_ceiling(b_45m)
    assert obs_45m["sub_bar_blind_spot"]["triggered"] is False
    assert obs_45m["verdict"] == "OBSERVABLE"


# 10. Causal universe mask zero-lookahead, manifest cutoff guard, and EXPOST_UNIVERSE_SURVIVORSHIP_BIAS
def test_causal_universe_mask_no_lookahead_and_cutoff_guard(tmp_path: Path):
    t0 = 1_767_225_600_000
    step = 3_600_000
    n_bars = 24 * 30
    ohlcv_20 = {
        f"COIN{k:02d}USDT": _make_ohlcv(t0, n_bars, step, base_px=10.0 + k, quote_vol=(k + 1) * 500_000.0, seed=20 + k)
        for k in range(20)
    }
    mask_orig = build_causal_universe_mask(ohlcv_20, top_n=10, vol_lookback_days=7.0, min_history_days=3.0, shift_bars=1)

    # Mutate quote_volume for ALL t >= t_cut (including AT t_cut!)
    t_cut = int(mask_orig.index[24 * 15])
    ohlcv_mut = {}
    for sym, df in ohlcv_20.items():
        dm = df.copy()
        dm.loc[dm["ts_ms"] >= t_cut, "quote_volume"] = 1e12 if sym.startswith("COIN00") else 1.0
        ohlcv_mut[sym] = dm
    mask_mut = build_causal_universe_mask(ohlcv_mut, top_n=10, vol_lookback_days=7.0, min_history_days=3.0, shift_bars=1)
    pd.testing.assert_frame_equal(mask_orig.loc[:t_cut], mask_mut.loc[:t_cut])

    # Manifest cutoff guard raises ValueError if any file exceeds cutoff_ts_ms
    mdir = tmp_path / "mkt_cutoff"
    mdir.mkdir()
    cutoff_ms = int(ohlcv_20["COIN00USDT"]["ts_ms"].iloc[100])
    (mdir / "universe_manifest.json").write_text(
        json.dumps({"schema": "rea-quant-universe/1", "universe_mode": "venue_top_liquid", "cutoff_ts_ms": cutoff_ms}),
        encoding="utf-8",
    )
    ohlcv_20["COIN00USDT"].to_csv(mdir / "COIN00USDT.csv.gz", index=False, compression="gzip")
    with pytest.raises(ValueError, match="cutoff"):
        load_local_market_dir(mdir, enforce_manifest_cutoff=True)

    # EXPOST_UNIVERSE_SURVIVORSHIP_BIAS emitted on ledger_only multi-symbol books
    syms_10 = [f"COIN{k:02d}USDT" for k in range(10)]
    pos_10 = [_make_pos(k, s, "LONG", t0 + k * step, t0 + (k + 2) * step) for k, s in enumerate(syms_10)]
    b_surv = LedgerBundle(
        "surv", "test", "acc", "src", "sha", positions=pos_10, market_ohlcv={s: ohlcv_20[s] for s in syms_10}
    )
    u_audit = validate_causal_universe(b_surv, archetype="cross_sectional_stat_arb")
    assert "EXPOST_UNIVERSE_SURVIVORSHIP_BIAS" in u_audit["warnings"]


# 11. Passive wick-ladder kernel: zero lookahead, stop-first, causal close_confirmed, VIRGIN spec tamper, MDD exactness
def test_passive_wick_ladder_kernel_zero_lookahead_and_stop_first(tmp_path: Path):
    t0 = 1_767_225_600_000
    step = 60_000

    # Construct deterministic 45-bar series:
    # Bar 10: LONG wick fill at 98.0 (open=100, near_offset=2%), crosses BOTH stop_px=96.04 (low=95) AND tp_px=99.96 (high=102)!
    # Bar 20: LONG wick fill at 98.0, low=97.5 (no stop), high=101.5 (>= tp=99.96) BUT close=99.2 (< tp=99.96)!
    #         NEITHER next_bar_strict NOR close_confirmed may exit on bar 20 (VETO-01 zero H/L lookahead)!
    # Bar 21: open=99.2, high=101.5, low=98.8, close=100.5 -> exits TP on bar 21 under BOTH modes!
    # Bar 30: LONG wick fill at 98.0, low=97.5 (no stop), high=101.5, close=100.3 (>= tp=99.96)!
    #         next_bar_strict holds to bar 31; close_confirmed exits strictly at close[30]=100.3!
    # Bar 31: open=100.3, high=101.0, low=99.8, close=100.5 -> exits TP on bar 31 under next_bar_strict!
    n = 45
    o = np.full(n, 100.0)
    h = np.full(n, 100.2)
    l = np.full(n, 99.8)
    c = np.full(n, 100.0)
    # Bar 10: hits BOTH stop (96.04) and TP (99.96)
    o[10], h[10], l[10], c[10] = 100.0, 102.0, 95.0, 101.0
    # Bar 20: fills 98.0, h=101.5 >= tp=99.96, BUT c=99.2 < tp=99.96 (unconfirmed at close!)
    o[20], h[20], l[20], c[20] = 100.0, 101.5, 97.5, 99.2
    o[21], h[21], l[21], c[21] = 99.2, 101.5, 98.8, 100.5
    # Bar 30: fills 98.0, no stop, c=100.3 >= tp=99.96 (confirmed at close!)
    o[30], h[30], l[30], c[30] = 100.0, 101.5, 97.5, 100.3
    o[31], h[31], l[31], c[31] = 100.3, 101.0, 99.8, 100.5
    df = pd.DataFrame(
        {"ts_ms": t0 + np.arange(n, dtype=np.int64) * step, "open": o, "high": h, "low": l, "close": c, "volume": 1000.0}
    )

    params = {
        "directions": ["LONG"],
        "anchor_mode": "open_bar",
        "near_offset_pct": 2.0,
        "rung_step_pct": 1.0,
        "max_rungs": 1,
        "tp_pct": 2.0,
        "price_stop_pct": 2.0,
        "cooldown_bars": 2,
        "cooldown_after_stop_bars": 2,
        "max_hold_bars": 10,
    }
    res_strict = run_passive_wick_ladder_kernel({"TESTUSDT": df}, params=params, timing="next_bar_strict", maker_fee_bps=2, taker_fee_bps=5, slippage_bps=0)
    res_cc = run_passive_wick_ladder_kernel({"TESTUSDT": df}, params=params, timing="close_confirmed", maker_fee_bps=2, taker_fee_bps=5, slippage_bps=0)

    # Bar 10 trade MUST be stop_loss (never take_profit!)
    t10_strict = next(t for t in res_strict["sim_trades"] if t["open_ts_ms"] == t0 + 10 * step)
    assert t10_strict["exit_reason"] == "stop_loss"

    # VETO-01 Part A: Bar 20 (h=101.5 >= tp=99.96 BUT c=99.2 < tp=99.96) -> NEITHER mode exits on bar 20!
    t20_strict = next(t for t in res_strict["sim_trades"] if t["open_ts_ms"] == t0 + 20 * step)
    t20_cc = next(t for t in res_cc["sim_trades"] if t["open_ts_ms"] == t0 + 20 * step)
    assert t20_strict["close_ts_ms"] == t0 + 21 * step
    assert t20_cc["close_ts_ms"] == t0 + 21 * step

    # VETO-01 Part B: Bar 30 (c=100.3 >= tp=99.96, no stop) -> next_bar_strict holds to bar 31; close_confirmed exits at c=100.3!
    t30_strict = next(t for t in res_strict["sim_trades"] if t["open_ts_ms"] == t0 + 30 * step)
    t30_cc = next(t for t in res_cc["sim_trades"] if t["open_ts_ms"] == t0 + 30 * step)
    assert t30_strict["close_ts_ms"] == t0 + 31 * step
    assert t30_cc["close_ts_ms"] == t0 + 30 * step
    assert abs(t30_cc["exit_px"] - 100.3) < 1e-6
    assert res_strict["headline"]["peak_intraday_mdd_pct"] <= res_strict["headline"]["realized_mdd_pct"] + 1e-9

    # VETO-04 Analytical MDD Check: single full-equity trade stopping out for -2.0% yields ~-2% intraday MDD (NEVER double-counted -4%!)
    df_mdd = pd.DataFrame(
        {
            "ts_ms": t0 + np.arange(5, dtype=np.int64) * step,
            "open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [100.0, 100.0, 100.0, 100.0, 100.0],
            "low": [100.0, 96.03, 100.0, 100.0, 100.0],  # fills at 98.0, stops out at exactly -2% (96.04)
            "close": [100.0, 99.0, 100.0, 100.0, 100.0],
            "volume": [1000.0] * 5,
            "funding_rate": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    res_mdd = run_passive_wick_ladder_kernel(
        {"MDDUSDT": df_mdd},
        params={**params, "rung_notional_pct_equity": 1.0},
        timing="next_bar_strict",
        initial_equity=10_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
    )
    assert abs(res_mdd["headline"]["realized_mdd_pct"] - (-2.0)) < 1e-3
    assert abs(res_mdd["headline"]["peak_intraday_mdd_pct"] - (-2.0)) < 1e-3

    # VETO-04 Surviving entry-bar close funding settlement check
    df_fund = pd.DataFrame(
        {
            "ts_ms": t0 + np.arange(4, dtype=np.int64) * step,
            "open": [100.0, 100.0, 99.0, 99.0],
            "high": [100.0, 100.0, 99.5, 99.5],
            "low": [100.0, 98.0, 98.5, 98.5],
            "close": [100.0, 98.0, 99.0, 99.0],
            "volume": [1000.0] * 4,
            "funding_rate": [0.0, 0.01, 0.0, 0.0],  # +1% funding settled on fill bar 1 close!
        }
    )
    res_pf = run_passive_wick_ladder_kernel(
        {"FUNDUSDT": df_fund},
        params={**params, "rung_notional_pct_equity": 1.0, "price_stop_pct": 10.0, "tp_pct": 10.0},
        timing="next_bar_strict",
        initial_equity=10_000.0,
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
    )
    # LONG pays +1% funding on entry bar 1 close: -1 * 0.01 * (10000/98) * 98 = -$100.0 exact!
    assert abs(res_pf["sim_trades"][0]["funding_usd"] - (-100.0)) < 1e-4

    # Zero-lookahead: perturbing bars > T leaves trades closing <= T bit-for-bit identical
    df_mut = df.copy()
    df_mut.loc[25:, ["open", "high", "low", "close"]] *= 5.0
    res_mut = run_passive_wick_ladder_kernel({"TESTUSDT": df_mut}, params=params, timing="next_bar_strict", maker_fee_bps=2, taker_fee_bps=5, slippage_bps=0)
    trades_le_22_a = [t for t in res_strict["sim_trades"] if t["close_ts_ms"] <= t0 + 22 * step]
    trades_le_22_b = [t for t in res_mut["sim_trades"] if t["close_ts_ms"] <= t0 + 22 * step]
    assert trades_le_22_a == trades_le_22_b

    # close_confirmed MUST be rejected under VIRGIN_LOCKBOX
    pkg = tmp_path / "pkg_pwl"
    mkt = tmp_path / "mkt_pwl"
    pkg.mkdir()
    mkt.mkdir()
    spec_doc = {"archetype": "passive_wick_ladder", "hardened_spec": {"price_stop_pct": 5.0}, "faithful_spec": {}}
    (pkg / "strategy_spec.json").write_text(json.dumps(spec_doc), encoding="utf-8")
    df.to_csv(mkt / "TESTUSDT.csv.gz", index=False, compression="gzip")
    freeze_virgin_lockbox(pkg, spec_doc, data_sha256="abc")
    with pytest.raises(ReplicationGovernanceError, match="close_confirmed"):
        run_replication(pkg, mkt, timing="close_confirmed", eval_tag="VIRGIN_LOCKBOX")

    # VETO-02: Post-freeze tamper of strategy_spec.json (while lockbox_freeze.json/.sha256 remain valid) MUST be refused!
    tampered_spec = {"archetype": "passive_wick_ladder", "hardened_spec": {"price_stop_pct": 19.0}, "faithful_spec": {}}
    (pkg / "strategy_spec.json").write_text(json.dumps(tampered_spec), encoding="utf-8")
    with pytest.raises(ReplicationGovernanceError, match="spec mismatch"):
        run_replication(pkg, mkt, timing="next_bar_strict", eval_tag="VIRGIN_LOCKBOX")

    # Restoring exact frozen spec succeeds & stamps verified lockbox_freeze_sha256 into replication_report.json!
    (pkg / "strategy_spec.json").write_text(json.dumps(spec_doc), encoding="utf-8")
    rep_ok = run_replication(pkg, mkt, out_dir=tmp_path / "virgin_ok", timing="next_bar_strict", eval_tag="VIRGIN_LOCKBOX")
    assert rep_ok["report"]["lockbox_freeze_sha256"] and len(rep_ok["report"]["lockbox_freeze_sha256"]) == 64

    # VIRGIN_LOCKBOX MUST also refuse to run once .lockbox_unsealed.lock already exists!
    (pkg / ".lockbox_unsealed.lock").write_text('{"verdict": "FAIL"}', encoding="utf-8")
    with pytest.raises(ReplicationGovernanceError, match="already unsealed"):
        run_replication(pkg, mkt, timing="next_bar_strict", eval_tag="VIRGIN_LOCKBOX")
    (pkg / ".lockbox_unsealed.lock").unlink()

    # Unknown / unsafe filter expressions MUST be rejected (ZERO eval!)
    with pytest.raises(ValueError):
        validate_entry_filters([{"feature": "__import__('os').system('ls')", "op": ">=", "threshold": 0.0}])
    with pytest.raises(ValueError):
        validate_entry_filters([{"feature": "ret_1", "op": "==", "threshold": 0.0}])


# 12. Cross-sectional kernel: qty-exact SHORT notional, exact funding, volume-leader handoff, daily_holdings & until truncation
def test_cross_sectional_kernel_qty_exact_short_notional_and_funding_flag(tmp_path: Path):
    from rea_quant.ingest.market_data import build_causal_universe_panel
    from rea_quant.reverse.kernels.cross_sectional import _compute_causal_cash_regime_mask

    t0 = 1_767_225_600_000
    step = 3_600_000
    # 1-symbol exact SHORT math test: eq=1.0, gross_short=0.5, open bar 0 @ 100, bar 1 rallies 100->200, bar 2 funding=+0.01 @ 200
    df1 = pd.DataFrame(
        {
            "ts_ms": [t0, t0 + step, t0 + 2 * step],
            "open": [100.0, 100.0, 200.0],
            "high": [100.0, 200.0, 200.0],
            "low": [100.0, 100.0, 200.0],
            "close": [100.0, 200.0, 200.0],
            "volume": [1000.0, 1000.0, 1000.0],
            "funding_rate": [0.0, 0.0, 0.01],
        }
    )
    res1 = run_cross_sectional_kernel(
        {"ONEUSDT": df1},
        mode="long_short_neutral",
        initial_equity=1.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
        explicit_targets_by_bar={0: {"ONEUSDT": -0.5}},
    )
    ba = res1["bar_accounting"]
    assert abs((ba[1]["mtm_equity"] - 1.0) - (-0.50)) < 1e-9
    assert abs(ba[1]["short_notional"] - 1.00) < 1e-9
    assert abs(ba[2]["funding_cf_bar"] - 0.01) < 1e-9

    # VETO-03: Volume-leader handoff ($1000 symbol -> $10 symbol, both smoothly rising) must NOT trigger fake crash!
    day_ms = 86_400_000
    n_h = 40
    ts_h = t0 + np.arange(n_h, dtype=np.int64) * day_ms
    px_big = 1000.0 * (1.01 ** np.arange(n_h))
    px_small = 10.0 * (1.01 ** np.arange(n_h))
    qv_big = np.where(np.arange(n_h) < 20, 10_000_000.0, 100_000.0)
    qv_small = np.where(np.arange(n_h) < 20, 1_000_000.0, 50_000_000.0)
    handoff_mkt = {
        "BIGUSDT": pd.DataFrame({"ts_ms": ts_h, "open": px_big, "high": px_big, "low": px_big, "close": px_big, "volume": qv_big / px_big, "quote_volume": qv_big}),
        "SMALLUSDT": pd.DataFrame({"ts_ms": ts_h, "open": px_small, "high": px_small, "low": px_small, "close": px_small, "volume": qv_small / px_small, "quote_volume": qv_small}),
    }
    h_panel = build_causal_universe_panel(handoff_mkt, top_n=2, vol_lookback_days=5.0, min_history_days=3.0, shift_bars=1)
    for r_name in ("bench_gt_sma20", "bench_gt_sma50", "bench_ret_7d_gt_0"):
        mask_r = _compute_causal_cash_regime_mask(h_panel, r_name)
        assert bool(mask_r.all()), f"VETO-03 regression: {r_name} falsely triggered on volume-leader price handoff!"

    # Multi-symbol causality: perturbing bars after day 30 leaves days 1..30 bit-for-bit identical
    n_days = 45
    mkt_ms = {
        f"M{k:02d}USDT": _make_ohlcv(t0, n_days, day_ms, base_px=100.0, drift=0.002 * (k - 4), vol=0.02, seed=30 + k)
        for k in range(10)
    }
    res_a = run_cross_sectional_kernel(mkt_ms, params={"factor": "skip14_2", "top_k_long": 3, "min_history_days": 5.0, "vol_lookback_days": 5.0}, mode="long_only")
    mkt_mut = {}
    t_day30 = t0 + 30 * day_ms
    for sym, df in mkt_ms.items():
        dm = df.copy()
        dm.loc[dm["ts_ms"] > t_day30, ["open", "high", "low", "close"]] *= 4.0
        mkt_mut[sym] = dm
    res_b = run_cross_sectional_kernel(mkt_mut, params={"factor": "skip14_2", "top_k_long": 3, "min_history_days": 5.0, "vol_lookback_days": 5.0}, mode="long_only")
    pd.testing.assert_frame_equal(
        res_a["daily_mtm_df"].iloc[:30].reset_index(drop=True),
        res_b["daily_mtm_df"].iloc[:30].reset_index(drop=True),
    )

    # VETO-04: replicate persists daily_holdings.json AND truncates exec_ohlcv < until_ms before benchmark selection!
    xs_mkt_dir = tmp_path / "xs_mkt"
    xs_mkt_dir.mkdir()
    for sym, df in mkt_ms.items():
        df.to_csv(xs_mkt_dir / f"{sym}.csv.gz", index=False, compression="gzip")
    xs_spec_path = tmp_path / "xs_spec.json"
    xs_spec_path.write_text(
        json.dumps({"archetype": "cross_sectional_stat_arb", "kernel_params": {"cross_sectional_rotational": {"factor": "skip14_2", "top_k_long": 3, "min_history_days": 5.0, "vol_lookback_days": 5.0}}}),
        encoding="utf-8",
    )
    xs_out = tmp_path / "xs_rep_out"
    run_replication(xs_spec_path, xs_mkt_dir, out_dir=xs_out, until=t_day30, eval_tag="DEV")
    assert (xs_out / "daily_holdings.json").exists()
    dh_doc = json.loads((xs_out / "daily_holdings.json").read_text(encoding="utf-8"))
    assert len(dh_doc) == 30

    # Funding-dominated L/S emits FUNDING_CONCENTRATION_RISK
    df_flat_a = pd.DataFrame(
        {"ts_ms": t0 + np.arange(30) * day_ms, "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "volume": 1000.0, "funding_rate": 0.005}
    )
    res_fc = run_cross_sectional_kernel(
        {"CARRYUSDT": df_flat_a},
        mode="long_short_neutral",
        initial_equity=10_000.0,
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        explicit_targets_by_bar={0: {"CARRYUSDT": -0.5}},
    )
    assert "FUNDING_CONCENTRATION_RISK" in res_fc["warnings"]


# 13. Asymmetric CTA kernel: entry-bar stop-first w/ adverse gap, MDD exactness, entry-bar funding, MTM & pyramiding
def test_asymmetric_cta_kernel_entrybar_stop_first_mtm_and_pyramiding():
    t0 = 1_767_225_600_000
    day_ms = 86_400_000

    # Part A: Entry bar opens at 100, dips to 96 (piercing stop 98), closes at 110 -> exits on bar t (`init_sl_entrybar`)
    n_a = 30
    o = np.full(n_a, 98.0)
    h = np.full(n_a, 99.0)
    l = np.full(n_a, 97.0)
    c = np.full(n_a, 98.0)
    # Bar 22 breaks out above 20-bar high 99.0 -> close[22] = 99.8 (triggers LONG at open[23])
    c[22] = 99.8
    h[22] = 99.9
    # Bar 23 (entry bar): open=100, low=96 (pierces 2% stop=98!), high=112, close=110
    o[23], h[23], l[23], c[23] = 100.0, 112.0, 96.0, 110.0
    df_eb = pd.DataFrame({"ts_ms": t0 + np.arange(n_a) * day_ms, "open": o, "high": h, "low": l, "close": c, "volume": 5000.0})
    res_eb = run_asymmetric_cta_kernel(
        {"EBUSDT": df_eb},
        params={
            "entry_lookback": 20,
            "init_sl_atr": 1.0,
            "init_sl_pct": 2.0,
            "risk_budget_pct": 2.0,
            "max_position_notional_pct": 100.0,
            "enable_pyramiding": False,
        },
        initial_equity=10_000.0,
        taker_fee_bps=0.0,
        slippage_bps=0.0,
    )
    assert res_eb["sim_trades"]
    assert res_eb["sim_trades"][0]["exit_reason"] == "init_sl_entrybar"
    assert res_eb["sim_trades"][0]["close_ts_ms"] == int(df_eb["ts_ms"].iloc[23])
    # VETO-04 Analytical MDD check: single 2%-risk trade stopping out MUST yield exact -2.0% intraday MDD (NEVER -4.0%!)
    assert abs(res_eb["headline"]["realized_mdd_pct"] - (-2.0)) < 1e-3
    assert abs(res_eb["headline"]["peak_intraday_mdd_pct"] - (-2.0)) < 1e-3

    # Part A2: Adverse open gap on bar t+1 (open=92 < stop=98) MUST exit at worse open=92 (never phantom 98!)
    # AND surviving entry bar 23 settles bar-23 close funding (`VETO-04`)!
    df_gap = df_eb.copy()
    df_gap.loc[23, ["open", "high", "low", "close"]] = [100.0, 101.0, 99.5, 100.5]
    df_gap.loc[24, ["open", "high", "low", "close"]] = [92.0, 95.0, 91.0, 94.0]
    fr_gap = np.zeros(n_a, dtype=float)
    fr_gap[23] = 0.01  # +1% funding on surviving entry bar 23 close
    df_gap["funding_rate"] = fr_gap
    res_gap = run_asymmetric_cta_kernel(
        {"GAPUSDT": df_gap},
        params={"entry_lookback": 20, "init_sl_atr": 1.0, "init_sl_pct": 2.0, "enable_pyramiding": False},
        taker_fee_bps=5.0,
        slippage_bps=0.0,
    )
    assert res_gap["sim_trades"][0]["exit_reason"] == "stop_loss_gap"
    assert abs(res_gap["sim_trades"][0]["exit_px"] - 92.0) < 1e-6
    assert res_gap["sim_trades"][0]["funding_usd"] < 0.0  # LONG paid bar-23 close funding!

    # Part B: 5-day linear winner -> positive daily_mtm_ret on ALL 5 days (r > 0.95 vs underlying) while realized PnL == 0 on days 1..4
    # PLUS rising series adds strictly at t+1 open & ratchets stop >= entry_px on add #1!
    n_b = 30
    o_b = np.full(n_b, 100.0)
    h_b = np.full(n_b, 100.5)
    l_b = np.full(n_b, 99.5)
    c_b = np.full(n_b, 100.0)
    # Breakout on bar 22 close -> enters at bar 23 open = 101, then climbs linearly across bars 23..27 (5 days)
    c_b[22] = 101.0
    h_b[22] = 101.0
    lin_px = [101.0, 105.0, 109.0, 113.0, 117.0, 121.0, 125.0]
    for k, px in enumerate(lin_px):
        bi = 23 + k
        o_b[bi] = px
        l_b[bi] = px - 0.1
        h_b[bi] = px + 3.5
        c_b[bi] = px + 3.0
    df_win = pd.DataFrame({"ts_ms": t0 + np.arange(n_b) * day_ms, "open": o_b, "high": h_b, "low": l_b, "close": c_b, "volume": 5000.0})
    res_win = run_asymmetric_cta_kernel(
        {"WINUSDT": df_win},
        params={"entry_lookback": 20, "init_sl_atr": 2.0, "pyramid_step_atr": 1.0, "max_adds": 2, "enable_pyramiding": True, "breakeven_ratchet_on_add1": True},
        taker_fee_bps=2.0,
        slippage_bps=0.0,
    )
    ddf = res_win["daily_mtm_df"]
    win_5 = ddf.iloc[23:28]
    assert (win_5["daily_mtm_ret"] > 0).all()
    assert (win_5["realized_daily_pnl"].iloc[:4].abs() < 1e-9).all()
    # Correlation of daily MTM equity vs underlying close across active days > 0.95
    corr = float(np.corrcoef(win_5["mtm_equity"].to_numpy(), c_b[23:28])[0, 1])
    assert corr > 0.95
    # Verify pyramiding add occurred at t+1 open and ratcheted stop >= initial_entry_px!
    assert len(res_win["add_events"]) >= 1
    first_add = res_win["add_events"][0]
    assert first_add["stop_px_after_add"] >= first_add["initial_entry_px"] - 1e-9
    add_bar_idx = int(np.searchsorted(df_win["ts_ms"].to_numpy(), first_add["add_ts_ms"]))
    assert abs(first_add["add_px"] - float(df_win["open"].iloc[add_bar_idx])) < 1e-6

    # Part C: Falling series after LONG entry -> adds == 0 (`forbid_averaging_down`)
    o_f, h_f, l_f, c_f = o_b.copy(), h_b.copy(), l_b.copy(), c_b.copy()
    fall_px = [101.0, 100.5, 100.0, 99.5, 99.0, 98.5, 98.0]
    for k, px in enumerate(fall_px):
        bi = 23 + k
        o_f[bi], h_f[bi], l_f[bi], c_f[bi] = px, px + 0.1, px - 0.1, px - 0.05
    df_fall = pd.DataFrame({"ts_ms": t0 + np.arange(n_b) * day_ms, "open": o_f, "high": h_f, "low": l_f, "close": c_f, "volume": 5000.0})
    res_fall = run_asymmetric_cta_kernel(
        {"FALLUSDT": df_fall},
        params={"entry_lookback": 20, "init_sl_atr": 10.0, "enable_pyramiding": True, "forbid_averaging_down": True},
        taker_fee_bps=2.0,
        slippage_bps=0.0,
    )
    assert len(res_fall["add_events"]) == 0
    assert all(t["adds_count"] == 0 for t in res_fall["sim_trades"])


# 14. Dual-bound N_raw & N_eff_corr HAC-DSR & TrialLedger hash-chain monotonicity
def test_dual_bound_hac_dsr_and_trial_ledger_monotonicity(tmp_path: Path):
    rng = np.random.default_rng(14)
    tl = TrialLedger(tmp_path / "trial_ledger.jsonl")
    base = rng.normal(0.002, 0.01, size=120)
    sharpes = []
    for k in range(10):
        # Correlated trials sharing base factor + small independent noise
        r = base + rng.normal(0.0, 0.004, size=120)
        sr = float(np.mean(r) / np.std(r, ddof=1))
        sharpes.append(sr)
        tl.append(f"trial_{k}", "test_kernel", "dev", T=120, sr_native=sr, daily_returns=r.tolist())

    rows = tl.read_all()
    assert len(rows) == 10
    assert tl.verify_hash_chain() is True

    ret_mat = tl.load_return_matrix()
    assert ret_mat is not None and ret_mat.shape == (120, 10)
    dsr = compute_dual_bound_dsr(base, trial_sharpes=sharpes, return_matrix=ret_mat, n_raw_override=10)
    assert dsr["n_raw"] == 10
    assert 1.0 <= dsr["n_eff_corr"] <= 10.0
    assert dsr["sr_star_n_raw"] >= dsr["sr_star_n_eff_corr"] >= 0.0


# 15. diagnose-gap recovers causal separator #1, quarantines pre-window sim trades & flags unobservable sleeve
def test_diagnose_gap_recovers_causal_separator_and_quarantines_pre_window(tmp_path: Path):
    rng = np.random.default_rng(15)
    t0 = 1_767_225_600_000
    step = 60_000
    # 90 days of hourly bars (2160 bars) with mark_close creating clean lagged abs_mark_basis_15m signal
    step_h = 3_600_000
    n_bars = 24 * 90
    df = _make_ohlcv(t0, n_bars, step_h, base_px=100.0, vol=0.005, seed=15)
    df["mark_close"] = df["close"].copy()

    # True SHORT entries occur on 60 bars where lagged abs_mark_basis_15m >= 0.005 (set mark_close off by 0.6% on bar b-1)
    # Naive simulator fires on those 60 TP bars PLUS 60 FP bars (where mark_close == close) PLUS 5 pre-window bars!
    dev_start_ms = t0 + 10 * 86_400_000
    dev_end_ms = t0 + 88 * 86_400_000
    tp_bars = list(range(24 * 12, 24 * 85, 28))[:60]
    fp_bars = [b + 10 for b in tp_bars]
    for b in tp_bars:
        df.loc[b - 1, "mark_close"] = float(df.loc[b - 1, "close"]) * 1.006

    # Also add an underpowered random LONG sleeve with only 8 TP trades (triggers DIRECTION_SLEEVE_UNOBSERVABLE!)
    long_tp_bars = [24 * 15 + k * 48 for k in range(8)]
    long_fp_bars = [24 * 15 + k * 48 + 12 for k in range(15)]

    mkt_dir = tmp_path / "mkt_gap"
    mkt_dir.mkdir()
    df.to_csv(mkt_dir / "TESTUSDT.csv.gz", index=False, compression="gzip")

    real_positions = []
    for k, b in enumerate(tp_bars):
        ot = int(df["ts_ms"].iloc[b])
        real_positions.append(_make_pos(k, "TESTUSDT", "SHORT", ot, ot + step_h, net_pnl=20.0))
    for k, b in enumerate(long_tp_bars):
        ot = int(df["ts_ms"].iloc[b])
        real_positions.append(_make_pos(1000 + k, "TESTUSDT", "LONG", ot, ot + step_h, net_pnl=10.0))
    bundle = LedgerBundle("gap15", "test", "acc", "src", "sha", positions=real_positions, market_ohlcv={"TESTUSDT": df})

    # Sim trades: 5 pre-window (< dev_start_ms) + 60 SHORT TP + 60 SHORT FP + 8 LONG TP + 15 LONG FP
    sim_trades = []
    tid = 0
    for b in range(10, 15):
        ot = int(df["ts_ms"].iloc[b])
        sim_trades.append({"trade_id": f"pre_{tid}", "symbol": "TESTUSDT", "direction": "SHORT", "open_ts_ms": ot, "close_ts_ms": ot + step_h, "net_pnl_usd": -5.0, "mae_pct": 1.0})
        tid += 1
    for b in tp_bars + fp_bars:
        ot = int(df["ts_ms"].iloc[b])
        sim_trades.append({"trade_id": f"s_{tid}", "symbol": "TESTUSDT", "direction": "SHORT", "open_ts_ms": ot, "close_ts_ms": ot + step_h, "net_pnl_usd": 10.0, "mae_pct": 1.0})
        tid += 1
    for b in long_tp_bars + long_fp_bars:
        ot = int(df["ts_ms"].iloc[b])
        sim_trades.append({"trade_id": f"l_{tid}", "symbol": "TESTUSDT", "direction": "LONG", "open_ts_ms": ot, "close_ts_ms": ot + step_h, "net_pnl_usd": 5.0, "mae_pct": 1.0})
        tid += 1

    sim_dir = tmp_path / "sim_gap"
    sim_dir.mkdir()
    (sim_dir / "sim_trades.json").write_text(json.dumps(sim_trades), encoding="utf-8")

    doc = run_gap_diagnosis(
        tmp_path,
        market_dir=mkt_dir,
        dev_start=dev_start_ms,
        dev_end=dev_end_ms,
        sim_path=sim_dir,
        out_dir=tmp_path / "gap_out",
        bundle_override=bundle,
    )
    assert doc["event_matching"]["unobserved_pre_window_count"] == 5
    top_sep = doc["causal_feature_separation"]["tp_vs_fp_pooled"]
    assert top_sep
    # abs_mark_basis_15m / abs_mark_basis_60m / mark_basis_1 recovered at #1 with fdr_q < 0.01 & 3/3 sub-periods!
    assert top_sep[0]["feature"] in ("abs_mark_basis_15m", "abs_mark_basis_60m", "mark_basis_1")
    assert top_sep[0]["fdr_q"] < 0.01
    assert top_sep[0]["subperiod_consistent"] == 3
    assert doc["residual_sleeve_audit"]["LONG"]["status"] == "DIRECTION_SLEEVE_UNOBSERVABLE"
    assert "DIRECTION_SLEEVE_UNOBSERVABLE" in doc["root_cause_tags"]


# 16. diagnose-gap XS high-vol outlier bias & underpowered causal cash-switch
def test_diagnose_gap_xs_vol_bias_and_underpowered_cash_switch():
    rng = np.random.default_rng(16)
    t0 = 1_767_225_600_000  # 00:00 UTC
    day_ms = 86_400_000
    n_days = 55

    # Build 40-symbol daily panel:
    # - 5 high-vol outliers (vol=0.14, big raw return so skip14_2 ranks them top-5, but lower Sharpe!)
    # - 5 smooth steady winners (vol=0.008, steady +0.5%/day -> highest vol_adj_skip14_2!)
    # - 30 flat/noise symbols
    mkt_40: dict[str, pd.DataFrame] = {}
    for k in range(40):
        sym = f"U{k:02d}USDT"
        if k < 5:
            # High-vol outliers: noisy large swings with net positive raw skip14_2
            rets = rng.normal(0.018, 0.14, size=n_days)
            rets = np.clip(rets, -0.25, 0.35)
        elif k < 10:
            # Steady smooth trend winners (highest vol_adj_skip14_2!)
            rets = rng.normal(0.006, 0.006, size=n_days)
        else:
            rets = rng.normal(-0.002, 0.02, size=n_days)
        c = 100.0 * np.exp(np.cumsum(rets))
        o = np.roll(c, 1)
        o[0] = 100.0
        mkt_40[sym] = pd.DataFrame(
            {
                "ts_ms": t0 + np.arange(n_days, dtype=np.int64) * day_ms,
                "open": o,
                "high": np.maximum(o, c) * 1.01,
                "low": np.minimum(o, c) * 0.99,
                "close": c,
                "volume": np.full(n_days, 10_000.0),
                "quote_volume": np.full(n_days, 1_000_000.0 * (2.0 if k == 5 else 1.0)),
            }
        )

    # True ledger selects top-5 by vol_adj_skip14_2 on active days (days 20..50)
    panel = build_causal_universe_mask(mkt_40, top_n=40, vol_lookback_days=10.0, min_history_days=7.0, shift_bars=1)
    from rea_quant.ingest.market_data import build_causal_universe_panel
    from rea_quant.reverse.kernels.cross_sectional import compute_causal_xs_factor_panel

    upanel = build_causal_universe_panel(mkt_40, top_n=40, vol_lookback_days=10.0, min_history_days=7.0, shift_bars=1)
    vscores, _ = compute_causal_xs_factor_panel(upanel, factor_name="vol_adj_skip14_2")
    syms = list(upanel.close.columns)

    positions = []
    pid = 0
    for d in range(20, 54):
        # Introduce 1 cash episode (days 35..40 inactive -> 2 transitions across 34-day span!)
        if 35 <= d <= 40:
            continue
        row_s = vscores.iloc[d]
        top5 = row_s.dropna().sort_values(ascending=False).index[:5].tolist()
        ot = t0 + d * day_ms
        for s in top5:
            positions.append(_make_pos(pid, s, "LONG", ot, ot + day_ms - 60_000, net_pnl=10.0))
            pid += 1

    xs_res = audit_xs_selection(
        positions,
        mkt_40,
        dev_start_ms=t0 + 20 * day_ms,
        dev_end_ms=t0 + 54 * day_ms,
        universe_top_n=40,
        rebalance_hour_utc=0,
    )
    assert xs_res["applicable"] is True
    by_f = {r["factor"]: r["mean_topk_overlap"] for r in xs_res["factor_ranking"]}
    assert by_f["vol_adj_skip14_2"] > by_f["skip14_2"]
    assert "FP_HIGH_VOL_OUTLIER_BIAS" in xs_res["root_cause_tags"]

    # Cash-switch audit: 1 cash episode (2 transitions) emits UNDERPOWERED_REGIME_CLASSIFIER
    cs_orig = audit_cash_regime_switch(
        positions,
        mkt_40,
        dev_start_ms=t0 + 20 * day_ms,
        dev_end_ms=t0 + 54 * day_ms,
        rebalance_hour_utc=0,
    )
    assert cs_orig["applicable"] is True
    assert cs_orig["n_cash_episodes"] == 1
    assert cs_orig["n_transitions"] == 2
    assert "UNDERPOWERED_REGIME_CLASSIFIER" in cs_orig["warnings"]

    # Causality canary: mutating day d=30 market bars leaves y_pred[d_idx] bit-for-bit invariant!
    d_mut_ts = t0 + 30 * day_ms
    mkt_mut = {}
    for sym, df in mkt_40.items():
        dm = df.copy()
        dm.loc[dm["ts_ms"] >= d_mut_ts, ["open", "high", "low", "close"]] *= 0.01
        mkt_mut[sym] = dm
    cs_mut = audit_cash_regime_switch(
        positions,
        mkt_mut,
        dev_start_ms=t0 + 20 * day_ms,
        dev_end_ms=t0 + 54 * day_ms,
        rebalance_hour_utc=0,
    )
    day_idx_30 = 30 - 20  # index 10 in [20..53]
    for rname in ("bench_gt_sma20", "bench_gt_sma50", "bench_ret_7d_gt_0", "universe_breadth_gt_50pct"):
        if rname in cs_orig["predictions"] and rname in cs_mut["predictions"]:
            assert cs_orig["predictions"][rname][: day_idx_30 + 1] == cs_mut["predictions"][rname][: day_idx_30 + 1]


# 17. Virgin Lockbox Barrier (exit 2, zero files written) & SPENT_DIAGNOSTIC refit ban + MTM scorecard
def test_diagnose_gap_virgin_barrier_and_spent_split_prohibition(tmp_path: Path):
    t0 = 1_767_225_600_000
    day_ms = 86_400_000
    virgin_start_ms = t0 + 20 * day_ms

    pkg = tmp_path / "pkg_vb"
    mkt = tmp_path / "mkt_vb"
    pkg.mkdir()
    mkt.mkdir()
    df = _make_ohlcv(t0, 40, day_ms, base_px=100.0, drift=0.01, seed=17)
    df.to_csv(mkt / "BTCUSDT.csv.gz", index=False, compression="gzip")

    pos_json = [
        {
            "positionId": f"p{k}",
            "symbol": "BTCUSDT",
            "side": "Long",
            "opened": t0 + k * day_ms,
            "closed": t0 + (k + 4) * day_ms,
            "avgCost": float(df["open"].iloc[k]),
            "avgClosePrice": float(df["close"].iloc[k + 4]),
            "closingPnl": float(df["close"].iloc[k + 4] - df["open"].iloc[k]) * 10.0,
            "maxOpenInterest": 10.0,
            "closedVolume": 10.0,
            "status": "Closed",
        }
        for k in range(0, 15, 5)
    ]
    (pkg / "positions.json").write_text(json.dumps(pos_json), encoding="utf-8")
    freeze_virgin_lockbox(pkg, {"archetype": "trend_momentum_breakout"}, data_sha256="abc", virgin_start_ts_ms=virgin_start_ms)

    # 1. Virgin Lockbox Barrier: CLI diagnose-gap --dev-end >= virgin_start MUST exit code 2 with ZERO files written!
    blocked_out = tmp_path / "must_not_exist"
    rc = cli_main(
        [
            "diagnose-gap",
            str(pkg),
            "--market-dir",
            str(mkt),
            "--dev-end",
            str(virgin_start_ms),
            "-o",
            str(blocked_out),
        ]
    )
    assert rc == 2
    assert not blocked_out.exists()

    # 2. SPENT_DIAGNOSTIC sets refit_prohibited=True, candidate_filters=[], and emits BEHAVIORAL_SKELETON_WITH_RESIDUAL_GAP
    # Construct low-event-F1 sim (shifted open timestamps -> 0 event TP) with high MTM daily PnL correlation!
    sim_dir = tmp_path / "sim_spent"
    sim_dir.mkdir()
    # Target holds BTCUSDT across days 0..19 -> target MTM daily PnL tracks BTC daily change
    sim_trades = [
        {
            "trade_id": "s1",
            "symbol": "BTCUSDT",
            "direction": "LONG",
            "open_ts_ms": t0 + 2 * day_ms,  # 2 days offset from real opens -> 0 matches within 60m!
            "close_ts_ms": t0 + 18 * day_ms,
            "net_pnl_usd": 100.0,
            "mae_pct": 1.0,
        }
    ]
    (sim_dir / "sim_trades.json").write_text(json.dumps(sim_trades), encoding="utf-8")
    # Build sim daily MTM matching BTC daily close changes closely
    dates = pd.to_datetime(df["ts_ms"].iloc[:19], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    d_pnl = df["close"].iloc[:19].diff().fillna(0.0).to_numpy() * 10.0
    sim_daily = pd.DataFrame(
        {
            "date_utc": dates,
            "mtm_equity": 10_000.0 + np.cumsum(d_pnl),
            "daily_mtm_ret": d_pnl / 10_000.0,
            "daily_mtm_pnl": d_pnl,
            "realized_daily_pnl": np.zeros(19),
            "active_positions_count": np.ones(19, dtype=int),
            "gross_exposure_pct": np.full(19, 10.0),
            "cash_regime_on": np.zeros(19, dtype=bool),
        }
    )
    sim_daily.to_csv(sim_dir / "daily_mtm_equity.csv", index=False)

    spent_out = tmp_path / "spent_diag_out"
    doc = run_gap_diagnosis(
        pkg,
        market_dir=mkt,
        sim_path=sim_dir,
        dev_end=virgin_start_ms - 1,
        eval_tag="SPENT_DIAGNOSTIC",
        out_dir=spent_out,
    )
    assert doc["refit_prohibited"] is True
    assert doc["candidate_filters"] == []
    assert doc["eval_tag"] == "SPENT_DIAGNOSTIC_NOT_VIRGIN_OOS"
    assert "DO NOT REFIT" in (spent_out / "gap_diagnosis.md").read_text(encoding="utf-8")
    assert doc["event_matching"]["tolerances"]["60m"]["f1"] == 0.0
    assert doc["replication_verdict"] == "BEHAVIORAL_SKELETON_WITH_RESIDUAL_GAP"


# 18. End-to-end v0.3 CLI smoke (demo -> replicate -> diagnose-gap -> check), SKILL.md < 8192B, zero-cost exit 2
def test_end_to_end_v03_cli_smoke_and_skill_budget(tmp_path: Path):
    demo_dir = tmp_path / "demo_mb"
    rep_dir = tmp_path / "rep_mb"
    gap_dir = tmp_path / "gap_mb"

    # 1. demo
    assert cli_main(["demo", "--archetype", "momentum_breakout", "-o", str(demo_dir), "--seed", "42"]) == 0
    assert (demo_dir / "STRATEGY.md").exists()
    assert (demo_dir / "market").exists()

    # 2. zero-cost replicate without --allow-zero-cost-debug MUST exit 2!
    rc_zero = cli_main(
        [
            "replicate",
            str(demo_dir),
            "--market-dir",
            str(demo_dir / "market"),
            "-o",
            str(tmp_path / "zero_cost_rep"),
            "--maker-fee-bps",
            "0",
            "--taker-fee-bps",
            "0",
            "--slippage-bps",
            "0",
        ]
    )
    assert rc_zero == 2

    # 3. replicate with realistic costs
    rc_rep = cli_main(
        [
            "replicate",
            str(demo_dir),
            "--market-dir",
            str(demo_dir / "market"),
            "-o",
            str(rep_dir),
            "--eval-tag",
            "DEV",
        ]
    )
    assert rc_rep == 0
    rep_json = json.loads((rep_dir / "replication_report.json").read_text(encoding="utf-8"))
    assert rep_json["schema"] == "rea-quant-replication/1"
    assert (rep_dir / "sim_trades.json").exists()
    assert (rep_dir / "daily_mtm_equity.csv").exists()
    assert (rep_dir / "trial_ledger.jsonl").exists()

    # 4. diagnose-gap
    rc_gap = cli_main(
        [
            "diagnose-gap",
            str(demo_dir),
            "--market-dir",
            str(demo_dir / "market"),
            "--sim",
            str(rep_dir),
            "--dev-end",
            "2030-01-01T00:00:00Z",
            "-o",
            str(gap_dir),
        ]
    )
    assert rc_gap == 0
    gap_json = json.loads((gap_dir / "gap_diagnosis.json").read_text(encoding="utf-8"))
    assert gap_json["schema"] == "rea-quant-gap-diagnosis/1"

    # 5. check STRATEGY.md conformance 10/10
    assert cli_main(["check", str(demo_dir)]) == 0
    assert validate_strategy_package(demo_dir)["ok"]

    # 6. SKILL.md strict < 8192 byte ceiling
    skill_md = Path(__file__).resolve().parent.parent / "skills" / "rea-quant" / "SKILL.md"
    assert skill_md.exists()
    assert skill_md.stat().st_size < 8192, f"SKILL.md is {skill_md.stat().st_size} bytes (>= 8192)!"


# 19. BUG-V03-B1: Benchmark causal features (`bench0_dist_ema20`) wired into asymmetric_cta & passive_wick_ladder with shift(1) causality
def test_benchmark_entry_filter_in_cta_and_ladder_causal_execution():
    t0 = 1_767_225_600_000
    day_ms = 86_400_000
    n = 45
    ts = t0 + np.arange(n, dtype=np.int64) * day_ms

    # High-volume benchmark steadily rising -> bench0_dist_ema20 > 0 on bars >= 5
    b_close = 100.0 + np.arange(n, dtype=float) * 1.2
    b_open = np.concatenate([[100.0], b_close[:-1]])
    df_bench = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": b_open,
            "high": np.maximum(b_open, b_close) + 0.5,
            "low": np.minimum(b_open, b_close) - 0.5,
            "close": b_close,
            "volume": np.full(n, 1e6),
            "quote_volume": np.full(n, 1e9),
        }
    )

    # Lower-volume alt flat at 100 on bars 0..30, breaks out on bar 31 -> Donchian LONG fires at open[32]
    # Bar 32 also dips intraday to 105.0 so passive_wick_ladder (near_offset_pct=1.5 from open=108) fills too!
    a_open = np.full(n, 100.0)
    a_high = np.full(n, 100.5)
    a_low = np.full(n, 99.5)
    a_close = np.full(n, 100.0)
    a_open[31], a_high[31], a_low[31], a_close[31] = 100.0, 108.5, 100.0, 108.0
    a_open[32], a_high[32], a_low[32], a_close[32] = 108.0, 111.0, 105.0, 110.5
    for bi in range(33, n):
        px = 110.5 + (bi - 32) * 0.6
        a_open[bi], a_high[bi], a_low[bi], a_close[bi] = px, px + 1.0, px - 0.5, px + 0.5
    df_alt = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": a_open,
            "high": a_high,
            "low": a_low,
            "close": a_close,
            "volume": np.full(n, 1e4),
            "quote_volume": np.full(n, 1e6),
        }
    )

    bench_filter = [{"feature": "bench0_dist_ema20", "op": ">=", "threshold": 0.0, "direction": "LONG"}]
    cta_params = {"entry_lookback": 20, "directions": ["LONG"], "entry_filters": bench_filter, "init_sl_atr": 4.0}
    res_cta = run_asymmetric_cta_kernel(
        {"BENCHUSDT": df_bench, "ALTUSDT": df_alt},
        params=cta_params,
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[32]),
    )
    alt_trades = [t for t in res_cta["sim_trades"] if t["symbol"] == "ALTUSDT"]
    assert len(alt_trades) >= 1
    assert alt_trades[0]["open_ts_ms"] == int(ts[32])

    # Impossible threshold blocks all entries (proves filter is actually evaluated, not ignored!)
    res_blocked = run_asymmetric_cta_kernel(
        {"BENCHUSDT": df_bench, "ALTUSDT": df_alt},
        params={
            "entry_lookback": 20,
            "directions": ["LONG"],
            "entry_filters": [{"feature": "bench0_dist_ema20", "op": "<=", "threshold": -0.5, "direction": "LONG"}],
        },
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[32]),
    )
    assert len(res_blocked["sim_trades"]) == 0

    # Strict shift(1) causality canary: crash BENCHUSDT on bar 32 and >= 32 (and zero its post-since volume!)
    # Decision at bar 32 sees ONLY completed bar 31 + pre-since benchmark volume -> ALTUSDT entry at bar 32 MUST be invariant!
    df_bench_fut_crash = df_bench.copy()
    df_bench_fut_crash.loc[32:, ["open", "high", "low", "close"]] *= 0.1
    df_bench_fut_crash.loc[32:, "quote_volume"] = 0.0
    res_cta_fut = run_asymmetric_cta_kernel(
        {"BENCHUSDT": df_bench_fut_crash, "ALTUSDT": df_alt},
        params=cta_params,
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[32]),
    )
    alt_fut = [t for t in res_cta_fut["sim_trades"] if t["symbol"] == "ALTUSDT"]
    assert len(alt_fut) >= 1
    assert alt_fut[0]["open_ts_ms"] == alt_trades[0]["open_ts_ms"]
    assert alt_fut[0]["entry_px"] == alt_trades[0]["entry_px"]
    assert alt_fut[0]["qty"] == alt_trades[0]["qty"]

    # Conversely, crashing BENCHUSDT on bar 31 (available BEFORE bar 32!) MUST turn bench0_dist_ema20 < 0 and block bar 32!
    df_bench_bar31_crash = df_bench.copy()
    df_bench_bar31_crash.loc[31, ["open", "high", "low", "close"]] *= 0.2
    res_cta_prev = run_asymmetric_cta_kernel(
        {"BENCHUSDT": df_bench_bar31_crash, "ALTUSDT": df_alt},
        params=cta_params,
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[32]),
    )
    assert not any(t["symbol"] == "ALTUSDT" and t["open_ts_ms"] == int(ts[32]) for t in res_cta_prev["sim_trades"])

    # Passive wick ladder also attaches causal bench0_* features and fills ALTUSDT on bar 32!
    res_pwl = run_passive_wick_ladder_kernel(
        {"BENCHUSDT": df_bench, "ALTUSDT": df_alt},
        params={
            "directions": ["LONG"],
            "near_offset_pct": 1.5,
            "max_rungs": 1,
            "tp_pct": 2.0,
            "price_stop_pct": 10.0,
            "entry_filters": bench_filter,
        },
        maker_fee_bps=1.0,
        taker_fee_bps=5.0,
        slippage_bps=2.0,
        since_ms=int(ts[32]),
    )
    assert any(t["symbol"] == "ALTUSDT" and t["open_ts_ms"] == int(ts[32]) for t in res_pwl["sim_trades"])


# 20. BUG-V03-B2: Volatility-aware tp_pct/max_hold_bars/keep_rank/gross_leverage & MAKER TP limit fee vs TAKER stop fee
def test_exit_tournament_low_vol_tp_calibration_and_maker_tp_fees():
    t0 = 1_767_225_600_000
    step_1m = 60_000
    df_1m = _make_ohlcv(t0, 60, step_1m, base_px=100.0, vol=0.0005, seed=20)
    # 12 closed low-vol winning trades with median unlevered return ~ 0.12% (0.0012)
    win_rets = [0.0009, 0.0010, 0.0011, 0.00115, 0.0012, 0.0012, 0.0012, 0.00125, 0.0013, 0.00135, 0.0014, 0.0015]
    positions = [
        _make_pos(
            k,
            "LOWVOLUSDT",
            "LONG",
            t0 + k * 5 * step_1m,
            t0 + (k * 5 + 3) * step_1m,
            notional_usd=1000.0,
            entry_px=100.0,
            net_pnl=1000.0 * r,
        )
        for k, r in enumerate(win_rets)
    ]
    bundle = LedgerBundle("lowvol20", "test", "acc", "src", "sha", positions=positions, market_ohlcv={"LOWVOLUSDT": df_1m})

    def _base_forensics(med_hold_sec: float = 180.0, mkt_close_share: float = 0.10, maker_ratio: float = 0.92) -> dict:
        return {
            "headline": {
                "unique_symbols": 1,
                "long_count": 12,
                "short_count": 0,
                "median_hold_sec": med_hold_sec,
                "pyramiding_index_mean_pct": 0.0,
            },
            "concurrency_and_exposure": {
                "peak_concurrent_positions": 2,
                "peak_gross_leverage_est": 1.5,
            },
            "sizing_law": {"dominant_sizing_law": "constant_equity_fraction"},
            "execution_modes": {
                "covered_positions": 12,
                "passive_limit_share": 0.90,
                "median_maker_ratio": maker_ratio,
            },
            "exit_slicing": {
                "market_close_share": mkt_close_share,
                "positions_with_3plus_equal_market_clips": 0,
                "median_clips_when_sliced": 1,
                "median_adjacent_market_gap_sec": None,
            },
            "ladder_and_ticks": {"median_step_pct": 0.1},
            "clock_regularity": {"dominant_utc_phase_hour": 0},
            "portfolio_waves": {"fixed_k_mode": 5},
        }

    botness = {"primary_archetype": "passive_wick_ladder", "runner_up_archetype": "mean_reversion_limit"}
    entry_rev = {
        "best_balanced_rules": [],
        "direction_sleeves": {"LONG": {"enabled_in_hardened": True}, "SHORT": {"enabled_in_hardened": False}},
        "passive_anchor_tournament": {"median_near_offset_pct": 0.15, "best_anchor_model": "open_bar"},
    }
    exit_tourn = {
        "winner": {"rule": "H5_fixed_hold_time", "calibrated_params": [5.0]},
        "stop_loss_audit": {"median_loser_mae_pct": 0.25},
    }

    spec = synthesize_faithful_vs_hardened_spec(bundle, _base_forensics(), botness, entry_rev, exit_tourn)
    pwl_kp = spec["kernel_params"]["passive_wick_ladder"]
    xs_kp = spec["kernel_params"]["cross_sectional_rotational"]
    # Calibrated from observed 0.12% winner median instead of hardcoded 1.5%!
    assert abs(pwl_kp["tp_pct"] - 0.12) < 1e-4
    assert pwl_kp["max_hold_bars"] == 5
    assert pwl_kp["exit_order_type"] == "MAKER"
    assert xs_kp["gross_leverage"] == 0.5
    assert xs_kp["weighting"] == "inv_vol"
    assert xs_kp["hysteresis_buffer"] == 3
    assert xs_kp["keep_rank"] == 8
    assert xs_kp["min_history_days"] == 30
    assert xs_kp["per_leg_stop_pct"] == 25.0
    assert xs_kp["target_ann_vol_pct"] == 10.0
    assert xs_kp["dd_throttle_pct"] == 5.0

    # Market closes switch exit_order_type -> TAKER while preserving hardened XS defaults
    spec_slow = synthesize_faithful_vs_hardened_spec(
        bundle, _base_forensics(med_hold_sec=48.0 * 3600.0, mkt_close_share=0.60), botness, entry_rev, exit_tourn
    )
    assert spec_slow["kernel_params"]["passive_wick_ladder"]["exit_order_type"] == "TAKER"
    assert spec_slow["kernel_params"]["cross_sectional_rotational"]["keep_rank"] == 8
    assert spec_slow["kernel_params"]["cross_sectional_rotational"]["hysteresis_buffer"] == 3

    # Verify passive_wick_ladder charges MAKER fee + 0 slippage on limit TP exit, but TAKER + slippage on stop_loss!
    # Bar 0: quiet warmup
    # Bar 1: open=100, low=99.0 -> LONG rung fills at 99.0 (tp=99.99, sl=97.02)
    # Bar 2: open=99.5, low=99.2, high=100.5, close=100.2 -> limit TP hit at 99.99 (MAKER fee=1bp, slip=0!)
    # Bar 3: open=100, low=99.0 -> LONG rung fills at 99.0 (sl=97.02)
    # Bar 4: open=99.0, low=96.5, high=99.5, close=97.0 -> stop_loss at 97.02 (TAKER fee=5bp + slip=10bp!)
    df_fee = pd.DataFrame(
        {
            "ts_ms": [t0 + i * step_1m for i in range(6)],
            "open": [100.0, 100.0, 99.5, 100.0, 99.0, 97.0],
            "high": [100.1, 100.0, 100.5, 100.0, 99.5, 97.5],
            "low": [99.9, 99.0, 99.2, 99.0, 96.5, 96.8],
            "close": [100.0, 99.5, 100.2, 99.5, 97.0, 97.2],
            "volume": [1000.0] * 6,
        }
    )
    res_fee = run_passive_wick_ladder_kernel(
        {"FEEUSDT": df_fee},
        params={
            "directions": ["LONG"],
            "near_offset_pct": 1.0,
            "max_rungs": 1,
            "tp_pct": 1.0,
            "price_stop_pct": 2.0,
            "exit_order_type": "MAKER",
            "cooldown_bars": 0,
            "cooldown_after_stop_bars": 0,
            "margin_per_rung_cap_pct_equity": 10.0,
        },
        timing="next_bar_strict",
        initial_equity=10_000.0,
        maker_fee_bps=1.0,
        taker_fee_bps=5.0,
        slippage_bps=10.0,
    )
    trades = res_fee["sim_trades"]
    assert len(trades) == 2

    # Trade 1: MAKER limit TP -> exit_px == 99.99 (zero slippage!), fee == 1bp entry + 1bp exit
    t_tp = trades[0]
    assert t_tp["exit_reason"] == "take_profit"
    assert abs(t_tp["exit_px"] - 99.99) < 1e-6
    exp_tp_fee = t_tp["qty"] * t_tp["entry_px"] * 0.0001 + t_tp["qty"] * 99.99 * 0.0001
    assert abs(t_tp["fee_usd"] - exp_tp_fee) < 1e-4

    # Trade 2: stop_loss -> ALWAYS pays TAKER fee (5bp) + slippage (10bp)!
    t_sl = trades[1]
    assert t_sl["exit_reason"] == "stop_loss"
    exp_sl_px = 97.02 * (1.0 - 0.0010)
    assert abs(t_sl["exit_px"] - exp_sl_px) < 1e-6
    exp_sl_fee = t_sl["qty"] * t_sl["entry_px"] * 0.0001 + t_sl["qty"] * exp_sl_px * 0.0005
    assert abs(t_sl["fee_usd"] - exp_sl_fee) < 1e-4


# 21. v0.3.1 Upgrade 1: Causal min_history_bars listing-age exclusion & XS per-leg intrabar hard stop + adverse open gap
def test_v031_xs_min_history_listing_age_and_per_leg_stop_loss():
    t0 = 1_767_225_600_000
    hr_ms = 3_600_000
    n_h = 1000
    # Part A: Newly listed high-volume pump token at bar 800 MUST be excluded by 720-bar (30d) listing-age floor!
    df_mature = _make_ohlcv(t0, n_h, hr_ms, base_px=100.0, vol=0.005, quote_vol=1e7, seed=210)
    df_new = _make_ohlcv(t0 + 800 * hr_ms, 200, hr_ms, base_px=10.0, vol=0.04, quote_vol=1e8, seed=211)

    mask_explicit = build_causal_universe_mask(
        {"MATUREUSDT": df_mature, "NEWPUMPUSDT": df_new},
        top_n=2,
        vol_lookback_days=7.0,
        min_history_bars=720,
        shift_bars=1,
    )
    assert not bool(mask_explicit["MATUREUSDT"].iloc[:720].any())
    assert bool(mask_explicit["MATUREUSDT"].iloc[720])
    assert not bool(mask_explicit["NEWPUMPUSDT"].any()), "Freshly listed token (<720 bars) must never enter causal universe!"

    # Default time-scaled 30d hygiene (min_history_bars=None, min_history_days=None) enforces the exact same 720h floor!
    mask_default = build_causal_universe_mask(
        {"MATUREUSDT": df_mature, "NEWPUMPUSDT": df_new},
        top_n=2,
        vol_lookback_days=7.0,
        shift_bars=1,
    )
    assert not bool(mask_default["MATUREUSDT"].iloc[:720].any())
    assert bool(mask_default["MATUREUSDT"].iloc[720])
    assert not bool(mask_default["NEWPUMPUSDT"].any())

    # Part B: Per-leg intrabar hard stop (`stop_loss`) & adverse open-gap (`stop_loss_gap`) in cross_sectional.py
    day_ms = 86_400_000
    ts_d = [t0 + i * day_ms for i in range(4)]
    # LONGCRASH: Day 0 open=100; Day 1 open=99, low=80 (pierces 12% stop at 88.0!), close=60 -> exits at 88.0 (`stop_loss`), MAE=12%
    df_lc = pd.DataFrame(
        {
            "ts_ms": ts_d,
            "open": [100.0, 99.0, 60.0, 60.0],
            "high": [101.0, 99.5, 61.0, 61.0],
            "low": [99.0, 80.0, 59.0, 59.0],
            "close": [100.0, 60.0, 60.0, 60.0],
            "volume": [1000.0] * 4,
        }
    )
    # SHORTSQUEEZE: Day 0 open=100; Day 1 gaps open at 130.0 (beyond 12% short stop 112.0!) -> exits at 130.0 (`stop_loss_gap`)
    df_sq = pd.DataFrame(
        {
            "ts_ms": ts_d,
            "open": [100.0, 130.0, 130.0, 130.0],
            "high": [101.0, 140.0, 132.0, 132.0],
            "low": [99.0, 128.0, 128.0, 128.0],
            "close": [100.0, 135.0, 130.0, 130.0],
            "volume": [1000.0] * 4,
        }
    )
    res_xs = run_cross_sectional_kernel(
        {"LONGCRASH": df_lc, "SHORTSQUEEZE": df_sq},
        params={"per_leg_stop_pct": 12.0},
        mode="long_short_neutral",
        initial_equity=10_000.0,
        taker_fee_bps=2.0,
        slippage_bps=3.0,
        explicit_targets_by_bar={0: {"LONGCRASH": 0.5, "SHORTSQUEEZE": -0.5}},
    )
    by_sym = {t["symbol"]: t for t in res_xs["sim_trades"]}
    assert by_sym["LONGCRASH"]["exit_reason"] == "stop_loss"
    assert abs(by_sym["LONGCRASH"]["exit_px"] - 88.0) < 1e-6
    assert abs(by_sym["LONGCRASH"]["mae_pct"] - 12.0) < 1e-4

    assert by_sym["SHORTSQUEEZE"]["exit_reason"] == "stop_loss_gap"
    assert abs(by_sym["SHORTSQUEEZE"]["exit_px"] - 130.0) < 1e-6
    assert abs(by_sym["SHORTSQUEEZE"]["mae_pct"] - 30.0) < 1e-4

    # Exact equity conservation (no double-counting of stopped-out legs in peak_intraday_mdd_pct!)
    fee_r = 5.0 / 10_000.0
    exp_eq = (
        10_000.0
        - 5000.0 * fee_r
        - 5000.0 * fee_r
        + 50.0 * (88.0 - 100.0)
        - 50.0 * 88.0 * fee_r
        - 50.0 * (130.0 - 100.0)
        - 50.0 * 130.0 * fee_r
    )
    exp_mdd_pct = (exp_eq - 10_000.0) / 10_000.0 * 100.0
    assert abs(res_xs["headline"]["roi_pct"] - exp_mdd_pct) < 0.02
    assert abs(res_xs["headline"]["peak_intraday_mdd_pct"] - exp_mdd_pct) < 0.05

    # VETO-2D-01: cross_sectional_rotational isolates faithful & hardened stops from single-asset v_spec.price_stop_pct!
    xs_spec_iso = {
        "archetype": "cross_sectional_stat_arb",
        "faithful_spec": {"price_stop_pct": 5.0},
        "hardened_spec": {"price_stop_pct": 3.0},
        "kernel_params": {"cross_sectional_rotational": {"per_leg_stop_pct": 12.0}},
    }
    p_faith = _extract_kernel_params(xs_spec_iso, "cross_sectional_rotational", "faithful")
    assert "per_leg_stop_pct" not in p_faith
    assert "price_stop_pct" not in p_faith
    assert "stop_loss_pct" not in p_faith
    # Faithful actually runs WITHOUT stop when faithful_spec has price_stop_pct=5.0!
    res_xs_faith = run_cross_sectional_kernel(
        {"LONGCRASH": df_lc, "SHORTSQUEEZE": df_sq},
        params=p_faith,
        mode="long_short_neutral",
        initial_equity=10_000.0,
        taker_fee_bps=2.0,
        slippage_bps=3.0,
        explicit_targets_by_bar={0: {"LONGCRASH": 0.5, "SHORTSQUEEZE": -0.5}},
    )
    assert all(t["exit_reason"] == "end_of_window" for t in res_xs_faith["sim_trades"])

    # Hardened fallback uses 15.0% when per_leg_stop_pct omitted even if hardened_spec.price_stop_pct=3.0!
    xs_spec_fallback = {
        "archetype": "cross_sectional_stat_arb",
        "hardened_spec": {"price_stop_pct": 3.0},
        "kernel_params": {"cross_sectional_rotational": {}},
    }
    p_hard_fb = _extract_kernel_params(xs_spec_fallback, "cross_sectional_rotational", "hardened")
    assert p_hard_fb["per_leg_stop_pct"] == 15.0
    assert "price_stop_pct" not in p_hard_fb


# 22. v0.3.1 Upgrade 2: Multi-primitive asymmetric_cta (ema_trend_pullback & mean_reversion_zscore) shift(1) causality + cash_regime_rule
def test_v031_cta_multi_primitive_causality_and_cash_regime_rule():
    t0 = 1_767_225_600_000
    day_ms = 86_400_000
    n = 48
    ts = t0 + np.arange(n, dtype=np.int64) * day_ms

    # Part A: ema_trend_pullback — clean uptrend (ema20 > ema50), bar 30 dips to ema20 & closes green -> LONG entry at open[31]!
    c = 100.0 + np.arange(n, dtype=float) * 1.0
    o = np.concatenate([[99.5], c[:-1]])
    h = np.maximum(o, c) + 0.6
    l = np.minimum(o, c) - 0.6
    # Bar 30: pullback wick down to ~ema20 (~120.5) and green close > open
    o[30], l[30], h[30], c[30] = 123.0, 120.0, 125.0, 124.5
    o[31], l[31], h[31], c[31] = 124.5, 124.0, 127.0, 126.5
    df_pb = pd.DataFrame({"ts_ms": ts, "open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 1e4), "quote_volume": np.full(n, 1e6)})

    res_pb = run_asymmetric_cta_kernel(
        {"PBUSDT": df_pb},
        params={"entry_primitive": "ema_trend_pullback", "directions": ["LONG"], "init_sl_atr": 4.0},
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[31]),
    )
    assert res_pb["sim_trades"]
    assert res_pb["sim_trades"][0]["open_ts_ms"] == int(ts[31])

    # Causality canary: mutate bar 31 high/low/close (keeping open[31] intact) & all bars > 31 -> entry on bar 31 invariant!
    df_pb_mut = df_pb.copy()
    df_pb_mut.loc[31, ["high", "close"]] = [135.0, 134.0]
    df_pb_mut.loc[32:, ["open", "high", "low", "close"]] *= 2.0
    res_pb_mut = run_asymmetric_cta_kernel(
        {"PBUSDT": df_pb_mut},
        params={"entry_primitive": "ema_trend_pullback", "directions": ["LONG"], "init_sl_atr": 4.0},
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[31]),
    )
    assert res_pb_mut["sim_trades"][0]["open_ts_ms"] == res_pb["sim_trades"][0]["open_ts_ms"]
    assert res_pb_mut["sim_trades"][0]["initial_entry_px"] == res_pb["sim_trades"][0]["initial_entry_px"]

    # Part B: mean_reversion_zscore — steady 100 -> plunge on bar 29 (z <= -1.5) -> green bounce on bar 30 -> LONG at open[31]!
    mo = np.full(n, 100.0)
    mh = np.full(n, 100.5)
    ml = np.full(n, 99.5)
    mc = np.full(n, 100.0)
    mo[29], mh[29], ml[29], mc[29] = 100.0, 100.0, 92.0, 92.5
    mo[30], mh[30], ml[30], mc[30] = 92.5, 95.0, 92.0, 94.5
    mo[31], mh[31], ml[31], mc[31] = 94.5, 99.0, 94.0, 98.5
    for bi in range(32, n):
        mo[bi], mh[bi], ml[bi], mc[bi] = 98.5, 100.5, 98.0, 100.0
    df_mr = pd.DataFrame({"ts_ms": ts, "open": mo, "high": mh, "low": ml, "close": mc, "volume": np.full(n, 1e4), "quote_volume": np.full(n, 1e6)})

    res_mr = run_asymmetric_cta_kernel(
        {"MRUSDT": df_mr},
        params={"entry_primitive": "mean_reversion_zscore", "z_entry": 1.5, "directions": ["LONG"], "init_sl_atr": 4.0},
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[31]),
    )
    assert res_mr["sim_trades"]
    assert res_mr["sim_trades"][0]["open_ts_ms"] == int(ts[31])

    df_mr_mut = df_mr.copy()
    df_mr_mut.loc[31, ["high", "close"]] = [120.0, 119.0]
    df_mr_mut.loc[32:, ["open", "high", "low", "close"]] *= 0.5
    res_mr_mut = run_asymmetric_cta_kernel(
        {"MRUSDT": df_mr_mut},
        params={"entry_primitive": "mean_reversion_zscore", "z_entry": 1.5, "directions": ["LONG"], "init_sl_atr": 4.0},
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[31]),
    )
    assert res_mr_mut["sim_trades"][0]["open_ts_ms"] == res_mr["sim_trades"][0]["open_ts_ms"]
    assert res_mr_mut["sim_trades"][0]["initial_entry_px"] == res_mr["sim_trades"][0]["initial_entry_px"]

    # Part C: Causal cash_regime_rule blocks new entries when high-volume benchmark < SMA20!
    b_close = 200.0 - np.arange(n, dtype=float) * 2.5  # strictly downtrending benchmark -> close < sma20!
    b_open = np.concatenate([[200.0], b_close[:-1]])
    df_bear_bench = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": b_open,
            "high": np.maximum(b_open, b_close) + 0.5,
            "low": np.minimum(b_open, b_close) - 0.5,
            "close": b_close,
            "volume": np.full(n, 1e6),
            "quote_volume": np.full(n, 1e9),
        }
    )
    res_gated = run_asymmetric_cta_kernel(
        {"BENCHUSDT": df_bear_bench, "PBUSDT": df_pb},
        params={"entry_primitive": "ema_trend_pullback", "directions": ["LONG"], "cash_regime_rule": "bench_gt_sma20"},
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        since_ms=int(ts[31]),
    )
    assert len(res_gated["sim_trades"]) == 0

    # Auto Dev primitive selection selects mean_reversion_zscore when Dev entries align with z-score dips!
    mr_bars = [31 + k for k in range(0, 1)]
    # Create 10 clean z-score dip events across a 160-bar series so _select_cta_entry_primitive has >= 8 entries
    n_sel = 160
    ts_sel = t0 + np.arange(n_sel, dtype=np.int64) * day_ms
    so = np.full(n_sel, 100.0)
    sh = np.full(n_sel, 100.4)
    sl = np.full(n_sel, 99.6)
    sc = np.full(n_sel, 100.0)
    sel_positions = []
    for k, b_idx in enumerate(range(35, 145, 11)):
        so[b_idx - 2], sh[b_idx - 2], sl[b_idx - 2], sc[b_idx - 2] = 100.0, 100.0, 91.0, 91.5
        so[b_idx - 1], sh[b_idx - 1], sl[b_idx - 1], sc[b_idx - 1] = 91.5, 94.5, 91.2, 94.0
        sel_positions.append(_make_pos(k, "SELUSDT", "LONG", int(ts_sel[b_idx]), int(ts_sel[b_idx + 2]), net_pnl=10.0))
    df_sel = pd.DataFrame({"ts_ms": ts_sel, "open": so, "high": sh, "low": sl, "close": sc, "volume": np.full(n_sel, 1e4)})
    b_sel = LedgerBundle("sel_mr", "test", "acc", "src", "sha", positions=sel_positions, market_ohlcv={"SELUSDT": df_sel})
    chosen_prim, prim_audit = _select_cta_entry_primitive(b_sel)
    assert chosen_prim == "mean_reversion_zscore", f"Expected mean_reversion_zscore, got {chosen_prim} ({prim_audit})"

    # VETO-2D-02b: universe_breadth_gt_50pct warmup bars MUST evaluate to True (never pandas NaN >= 0.50 -> False!)
    b_map = compute_causal_cash_regime_map({"BENCHUSDT": df_bear_bench, "PBUSDT": df_pb}, "universe_breadth_gt_50pct")
    assert all(b_map[int(ts[i])] is True for i in range(5)), "Warmup bars for universe_breadth_gt_50pct must default to True!"


# 23. v0.3.1 Upgrade 3A: MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE gate (positive trigger + negative controls)
def test_v031_microstructure_spread_capture_unreplicable_gate(tmp_path: Path):
    t0 = 1_767_225_600_000
    step_1m = 60_000
    df_1m = _make_ohlcv(t0, 300, step_1m, base_px=100.0, vol=0.0005, seed=23)

    # 100%-maker 0.08%-move scalper: 24 wins (+0.08%, +$0.80) + 1 big loss (-2.0%, -$20.0), 5m holds (> 1m bar!)
    mm_pos = []
    for k in range(25):
        ot = t0 + (40 + k * 8) * step_1m
        ct = ot + 5 * step_1m
        is_loss = k == 24
        r = -0.02 if is_loss else 0.0008
        p = _make_pos(k, "GOLDUSDT", "LONG", ot, ct, notional_usd=1000.0, entry_px=100.0, net_pnl=1000.0 * r)
        p.maker_ratio = 1.0
        mm_pos.append(p)

    bundle_mm = LedgerBundle("mm_scalp", "test", "acc", "src", "sha", positions=mm_pos, market_ohlcv={"GOLDUSDT": df_1m})
    obs_mm = run_observability_ceiling(bundle_mm)
    assert obs_mm["microstructure_spread_capture_unreplicable"] is True
    assert "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" in obs_mm["warnings"]

    # Full dissect surfaces MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE in STRATEGY.md Kill-Switches & Unresolved Gaps!
    out_mm = tmp_path / "mm_dissect"
    dissect_bundle(bundle_mm, out_mm, seed=42)
    s_md = (out_mm / "STRATEGY.md").read_text(encoding="utf-8")
    assert "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" in s_md

    # Negative Control 1: With 1s coverage, gate does NOT falsely trigger!
    df_1s = _make_ohlcv(t0, 60, 1_000, base_px=100.0, vol=0.0001, seed=231)
    bundle_mm_1s = LedgerBundle(
        "mm_scalp_1s",
        "test",
        "acc",
        "src",
        "sha",
        positions=mm_pos,
        market_ohlcv={"GOLDUSDT": df_1m},
        market_1s={"GOLDUSDT": df_1s},
    )
    obs_mm_1s = run_observability_ceiling(bundle_mm_1s)
    assert obs_mm_1s["microstructure_spread_capture_unreplicable"] is False

    # Negative Control 2: Normal breakout book (payoff >= 1.5, median |ret| >= 1.5%, multi-bar holds) -> False!
    brk_pos = []
    for k in range(25):
        ot = t0 + (40 + k * 8) * step_1m
        ct = ot + 5 * step_1m
        r = 0.025 if (k % 2 == 0) else -0.012
        p = _make_pos(k, "GOLDUSDT", "LONG", ot, ct, notional_usd=1000.0, entry_px=100.0, net_pnl=1000.0 * r)
        p.maker_ratio = 0.30
        brk_pos.append(p)
    bundle_brk = LedgerBundle("normal_brk", "test", "acc", "src", "sha", positions=brk_pos, market_ohlcv={"GOLDUSDT": df_1m})
    obs_brk = run_observability_ceiling(bundle_brk)
    assert obs_brk["microstructure_spread_capture_unreplicable"] is False

    # Stage 2D Hardening: 100%-WR (0-loss) 100%-maker < 20bp scalper (payoff_ratio is None) ALSO triggers cleanly!
    mm_zero_loss = []
    for k in range(20):
        ot = t0 + (40 + k * 8) * step_1m
        ct = ot + 5 * step_1m
        p = _make_pos(k, "GOLDUSDT", "LONG", ot, ct, notional_usd=1000.0, entry_px=100.0, net_pnl=0.80)
        p.maker_ratio = 1.0
        mm_zero_loss.append(p)
    b_zl = LedgerBundle("mm_0loss", "test", "acc", "src", "sha", positions=mm_zero_loss, market_ohlcv={"GOLDUSDT": df_1m})
    obs_zl = run_observability_ceiling(b_zl)
    assert obs_zl["microstructure_spread_capture_unreplicable"] is True
    assert "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" in obs_zl["warnings"]


# 24. v0.3.1 Upgrade 3B: diagnose-gap Recall/Trade-Ratio Guard & non-underpowered recommended_cash_regime_rule
def test_v031_diagnose_gap_recall_guard_and_recommended_cash_rule(tmp_path: Path):
    # Part A: Recall / Trade-Ratio Preservation Guard blocks an over-pruning 2nd orthogonal filter!
    t0 = 1_767_225_600_000
    step_h = 3_600_000
    tp_rows = []
    fp_rows = []
    # 100 TPs + 100 FPs; n_real_dev_positions = 200 -> min_remaining_sim = max(10, 0.25*200) = 50!
    # Feature f1 cleanly separates TPs (f1 >= 10 on 65 TPs & 5 FPs -> retains 70 sim trades >= 50, 65% TP recall -> KEEP!)
    # Feature f2 is orthogonal to f1 and separates a disjoint subset of TPs (f2 >= 10 on 35 OTHER TPs + 5 overlapping TPs ->
    # stacking f2 on top of f1 would crush sim_retained to 5 (< 50) & TP recall to 5% (< 20%) -> MUST BE REJECTED!)
    rng = np.random.default_rng(24)
    for i in range(100):
        ts_i = t0 + i * 2 * step_h
        if i < 5:
            f1_v, f2_v = float(15.0 + rng.uniform(0, 1)), float(15.0 + rng.uniform(0, 1))
        elif i < 65:
            f1_v, f2_v = float(15.0 + rng.uniform(0, 1)), float(rng.uniform(-5, -1))
        else:
            f1_v, f2_v = float(rng.uniform(-5, -1)), float(15.0 + rng.uniform(0, 1))
        tp_rows.append({"ts_ms": ts_i, "features": {"ret_15m": f1_v, "rv_60m": f2_v}})
    for i in range(100):
        ts_i = t0 + (i * 2 + 1) * step_h
        f1_v = float(15.0 + rng.uniform(0, 1)) if i < 5 else float(rng.uniform(-5, -1))
        f2_v = float(rng.uniform(-5, -1))
        fp_rows.append({"ts_ms": ts_i, "features": {"ret_15m": f1_v, "rv_60m": f2_v}})

    sep_rows = [
        {"feature": "ret_15m", "preferred_op": ">=", "fdr_q": 0.001, "cliffs_delta": 0.60, "subperiod_consistent": 3, "subperiod_tested": 3},
        {"feature": "rv_60m", "preferred_op": ">=", "fdr_q": 0.002, "cliffs_delta": 0.35, "subperiod_consistent": 3, "subperiod_tested": 3},
    ]
    rejected: list[dict] = []
    shortlist = _build_orthogonality_loso_shortlist(
        tp_rows,
        fp_rows,
        sep_rows,
        fdr_alpha=0.05,
        n_subperiods=3,
        max_clauses=3,
        direction="BOTH",
        n_real_dev_positions=200,
        rejected_out=rejected,
    )
    assert len(shortlist) == 1
    assert shortlist[0]["feature"] == "ret_15m"
    assert shortlist[0]["stack_tp_recall"] >= 0.20
    assert shortlist[0]["stack_sim_retained"] >= 50
    assert any(r["feature"] == "rv_60m" and r["reason"] == "RECALL_OR_TRADE_RATIO_GUARD_REJECTED" for r in rejected)

    # Part B: Non-underpowered cash-switch audit (`>= 4` cash episodes, `>= 6` transitions, `bal_acc >= 0.60`) surfaces `recommended_cash_regime_rule`!
    day_ms = 86_400_000
    n_days = 160
    # Oscillating benchmark with 6 full cycles so close > sma20 switches ON/OFF >= 5 distinct cash episodes!
    idx_d = np.arange(n_days, dtype=float)
    b_c = 100.0 + 18.0 * np.sin(2.0 * np.pi * idx_d / 24.0)
    b_o = np.concatenate([[b_c[0]], b_c[:-1]])
    df_osc = pd.DataFrame(
        {
            "ts_ms": t0 + np.arange(n_days, dtype=np.int64) * day_ms,
            "open": b_o,
            "high": np.maximum(b_o, b_c) + 0.5,
            "low": np.minimum(b_o, b_c) - 0.5,
            "close": b_c,
            "volume": np.full(n_days, 1e5),
            "quote_volume": np.full(n_days, 1e8),
        }
    )
    mkt_dir = tmp_path / "mkt_cash"
    mkt_dir.mkdir()
    df_osc.to_csv(mkt_dir / "BENCHUSDT.csv.gz", index=False, compression="gzip")

    sma20_lag = pd.Series(b_c).rolling(20, min_periods=5).mean().shift(1)
    c_lag = pd.Series(b_c).shift(1)
    real_pos = []
    pid = 0
    for d in range(25, 155):
        if bool(c_lag.iloc[d] > sma20_lag.iloc[d]):
            ot = t0 + d * day_ms
            real_pos.append(_make_pos(pid, "BENCHUSDT", "LONG", ot, ot + day_ms - 60_000, net_pnl=10.0))
            pid += 1
    b_cash = LedgerBundle("cash24", "test", "acc", "src", "sha", positions=real_pos, market_ohlcv={"BENCHUSDT": df_osc})
    doc = run_gap_diagnosis(
        tmp_path,
        market_dir=mkt_dir,
        dev_start=t0 + 25 * day_ms,
        dev_end=t0 + 155 * day_ms,
        out_dir=tmp_path / "gap_cash",
        bundle_override=b_cash,
        rebalance_hour_utc=0,
    )
    assert doc["cash_switch_audit"]["applicable"] is True
    assert doc["cash_switch_audit"]["underpowered"] is False
    assert doc["cash_switch_audit"]["n_cash_episodes"] >= 4
    assert doc["recommended_cash_regime_rule"] == "bench_gt_sma20"

    # VETO-2D-02a: When ONLY endogenous rules qualify (never exogenous), recommended_cash_regime_rule MUST remain None!
    df_flat = pd.DataFrame(
        {
            "ts_ms": t0 + np.arange(n_days, dtype=np.int64) * day_ms,
            "open": np.full(n_days, 100.0),
            "high": np.full(n_days, 100.5),
            "low": np.full(n_days, 99.5),
            "close": np.full(n_days, 100.0),
            "volume": np.full(n_days, 1e5),
            "quote_volume": np.full(n_days, 1e8),
        }
    )
    mkt_endo = tmp_path / "mkt_endo"
    mkt_endo.mkdir()
    df_flat.to_csv(mkt_endo / "FLATUSDT.csv.gz", index=False, compression="gzip")

    # Endogenous NAV dips > 5% below peak in 6 alternating episodes; trader goes to cash iff prior NAV DD <= -5%
    eq_pts: list[EquityPoint] = []
    endo_pos: list[CanonicalPosition] = []
    ep_id = 0
    for d in range(n_days):
        # Cycle of 20 days: 10d healthy NAV=100, 10d drawdown NAV=90 (-10% DD)
        in_dd = (d % 20) >= 10
        eq_pts.append(EquityPoint(timestamp_ms=t0 + d * day_ms - 1_000, equity_usd=9000.0 if in_dd else 10_000.0))
        if 25 <= d < 155 and not in_dd:
            ot = t0 + d * day_ms
            endo_pos.append(_make_pos(ep_id, "FLATUSDT", "LONG", ot, ot + day_ms - 60_000, net_pnl=10.0))
            ep_id += 1
    b_endo = LedgerBundle(
        "endo24", "test", "acc", "src", "sha", positions=endo_pos, equity_curve=eq_pts, market_ohlcv={"FLATUSDT": df_flat}
    )
    doc_endo = run_gap_diagnosis(
        tmp_path,
        market_dir=mkt_endo,
        dev_start=t0 + 25 * day_ms,
        dev_end=t0 + 155 * day_ms,
        out_dir=tmp_path / "gap_endo",
        bundle_override=b_endo,
        rebalance_hour_utc=0,
    )
    assert doc_endo["cash_switch_audit"]["underpowered"] is False
    assert doc_endo["recommended_cash_regime_rule"] is None, "Endogenous rule must NEVER populate executable recommended_cash_regime_rule!"
    assert doc_endo["endogenous_regime_advisory"] in ("prior_nav_gt_sma10", "prior_dd_gt_neg5pct")


# 25. v0.3.1 Upgrade 4: Pre-freeze governance gate in `lockbox freeze` (disabled sleeve, ROI <= 0, microstructure gate)
def test_v031_lockbox_freeze_pre_freeze_governance_gate(tmp_path: Path):
    # Case 1: Disabled-sleeve override blocked unless --allow-underpowered-research-freeze is passed
    d1 = tmp_path / "lb_sleeve"
    d1.mkdir()
    bad_sleeve_spec = {
        "archetype": "trend_momentum_breakout",
        "direction_sleeves": {
            "LONG": {"status": "LOW_CONFIDENCE_DISABLED_IN_HARDENED", "enabled_in_hardened": False},
            "SHORT": {"status": "OBSERVABLE_ACTIVE", "enabled_in_hardened": True},
        },
        "hardened_spec": {"enabled_directions": ["LONG", "SHORT"]},
    }
    (d1 / "strategy_spec.json").write_text(json.dumps(bad_sleeve_spec), encoding="utf-8")
    gov1 = validate_lockbox_freeze_governance(bad_sleeve_spec, spec_variant="hardened")
    assert gov1["ok"] is False
    assert "FREEZE_DISABLED_SLEEVE_OVERRIDE" in gov1["warnings"]

    assert cli_main(["lockbox", "freeze", str(d1)]) == 2
    assert not (d1 / "lockbox_freeze.json").exists()

    # Research override succeeds and stamps FREEZE_DISABLED_SLEEVE_OVERRIDE into lockbox_freeze.json
    assert cli_main(["lockbox", "freeze", str(d1), "--allow-underpowered-research-freeze"]) == 0
    fz1 = json.loads((d1 / "lockbox_freeze.json").read_text(encoding="utf-8"))
    assert fz1["underpowered_research_freeze"] is True
    assert "FREEZE_DISABLED_SLEEVE_OVERRIDE" in fz1["governance_warnings"]

    # Case 2: Negative Dev ROI in --replication-report blocked!
    d2 = tmp_path / "lb_neg_roi"
    d2.mkdir()
    clean_spec = {
        "archetype": "trend_momentum_breakout",
        "direction_sleeves": {"SHORT": {"status": "OBSERVABLE_ACTIVE", "enabled_in_hardened": True}},
        "hardened_spec": {"enabled_directions": ["SHORT"]},
    }
    (d2 / "strategy_spec.json").write_text(json.dumps(clean_spec), encoding="utf-8")
    rep_neg = d2 / "rep_neg.json"
    rep_neg.write_text(
        json.dumps({"headline": {"roi_pct": -3.5}, "dsr": {"underpowered_track_record": False}, "quarterly_stability": [{"roi_pct": 1.0}]}),
        encoding="utf-8",
    )
    assert cli_main(["lockbox", "freeze", str(d2), "--replication-report", str(rep_neg)]) == 2
    assert not (d2 / "lockbox_freeze.json").exists()

    # Case 3: observability.microstructure_spread_capture_unreplicable == True in forensics.json blocked!
    d3 = tmp_path / "lb_micro"
    d3.mkdir()
    (d3 / "strategy_spec.json").write_text(json.dumps(clean_spec), encoding="utf-8")
    (d3 / "forensics.json").write_text(
        json.dumps({"fingerprint": {"source_sha256": "abc"}, "observability": {"microstructure_spread_capture_unreplicable": True}}),
        encoding="utf-8",
    )
    assert cli_main(["lockbox", "freeze", str(d3)]) == 2
    assert not (d3 / "lockbox_freeze.json").exists()

    # Case 4: Clean positive Dev ROI + valid sleeves + non-microstructure freezes cleanly (exit 0)!
    d4 = tmp_path / "lb_clean"
    d4.mkdir()
    (d4 / "strategy_spec.json").write_text(json.dumps(clean_spec), encoding="utf-8")
    rep_ok = d4 / "rep_ok.json"
    rep_ok.write_text(
        json.dumps(
            {
                "headline": {"roi_pct": 14.2},
                "dsr": {"underpowered_track_record": False},
                "quarterly_stability": [{"roi_pct": 5.0}, {"roi_pct": 9.0}],
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["lockbox", "freeze", str(d4), "--replication-report", str(rep_ok)]) == 0
    assert (d4 / "lockbox_freeze.json").exists()


# 26. v0.3.2 Upgrade 1: Causal XS vol-targeting (de-risk only, shift(1) invariant), DD throttle hysteresis & faithful isolation
def test_v032_xs_causal_vol_targeting_dd_throttle_and_faithful_isolation():
    t0 = 1_767_225_600_000
    day_ms = 86_400_000
    n_days = 40
    ts = t0 + np.arange(n_days, dtype=np.int64) * day_ms

    # Part A: High-vol 2-symbol panel (~85% ann realized vol >> 10% target) -> vol_scale strictly in [0.25, 1.0)
    rets_a = np.array([0.05 if (k % 2 == 0) else -0.045 for k in range(n_days)], dtype=float)
    rets_b = np.array([-0.04 if (k % 2 == 0) else 0.045 for k in range(n_days)], dtype=float)
    c_a = 100.0 * np.cumprod(1.0 + rets_a)
    c_b = 100.0 * np.cumprod(1.0 + rets_b)
    o_a = np.concatenate([[100.0], c_a[:-1]])
    o_b = np.concatenate([[100.0], c_b[:-1]])
    df_a = pd.DataFrame({"ts_ms": ts, "open": o_a, "high": np.maximum(o_a, c_a) * 1.01, "low": np.minimum(o_a, c_a) * 0.99, "close": c_a, "volume": np.full(n_days, 1e5)})
    df_b = pd.DataFrame({"ts_ms": ts, "open": o_b, "high": np.maximum(o_b, c_b) * 1.01, "low": np.minimum(o_b, c_b) * 0.99, "close": c_b, "volume": np.full(n_days, 1e5)})
    targets = {d: {"AUSDT": 0.5, "BUSDT": -0.5} for d in range(n_days)}

    res_vt = run_cross_sectional_kernel(
        {"AUSDT": df_a, "BUSDT": df_b},
        params={"target_ann_vol_pct": 10.0, "vol_target_lookback_days": 20, "dd_throttle_pct": 5.0, "dd_throttle_scale": 0.5},
        mode="long_short_neutral",
        initial_equity=10_000.0,
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        explicit_targets_by_bar=targets,
    )
    ba = res_vt["bar_accounting"]
    # Warmup days 0..9 (<10 completed prior daily returns) keep vol_scale == 1.0
    assert all(abs(ba[d]["vol_scale"] - 1.0) < 1e-9 for d in range(10))
    # After 20 high-vol days, day 22 MUST de-risk strictly below 1.0 (and >= 0.25 floor, never lever > 1.0!)
    assert 0.25 <= ba[22]["vol_scale"] < 1.0
    assert all(0.25 <= row["vol_scale"] <= 1.0 for row in ba)

    # Strict shift(1) causality canary: mutating day 22 and all bars >= 22 leaves day-22 vol_scale & dd_throttled bit-for-bit identical!
    df_a_mut = df_a.copy()
    df_b_mut = df_b.copy()
    df_a_mut.loc[22:, ["open", "high", "low", "close"]] *= 5.0
    df_b_mut.loc[22:, ["open", "high", "low", "close"]] *= 0.2
    res_vt_mut = run_cross_sectional_kernel(
        {"AUSDT": df_a_mut, "BUSDT": df_b_mut},
        params={"target_ann_vol_pct": 10.0, "vol_target_lookback_days": 20, "dd_throttle_pct": 5.0, "dd_throttle_scale": 0.5},
        mode="long_short_neutral",
        initial_equity=10_000.0,
        taker_fee_bps=2.0,
        slippage_bps=1.0,
        explicit_targets_by_bar=targets,
    )
    ba_mut = res_vt_mut["bar_accounting"]
    assert ba_mut[22]["vol_scale"] == ba[22]["vol_scale"]
    assert ba_mut[22]["dd_throttled"] == ba[22]["dd_throttled"]
    assert ba_mut[22]["eff_risk_scale"] == ba[22]["eff_risk_scale"]

    # Part B: DD throttle hysteresis (enter at prior_dd <= -5%, stay throttled at -3.5%, exit once prior_dd >= -2.5%)
    n_dd = 8
    ts_dd = t0 + np.arange(n_dd, dtype=np.int64) * day_ms
    # Day 0: 100 -> 100 (eq ~ 10000); Day 1: 100 -> 93 (eq ~ 9300, -7% DD <= -5%)
    # Day 2 rebalance sees prior_dd = -7% -> throttles to 0.5x! Price 93 -> 96 (eq ~ 9450, -5.5% DD -> still throttled)
    # Day 3: 96 -> 100 (eq ~ 9645, -3.55% DD -> hysteresis KEEPS throttle ON because -3.55% < -2.5%!)
    # Day 4: 100 -> 106 (eq ~ 9935, -0.65% DD >= -2.5%!) -> Day 5 rebalance exits throttle back to 1.0x!
    px_o = [100.0, 100.0, 93.0, 96.0, 100.0, 106.0, 106.0, 106.0]
    px_c = [100.0, 93.0, 96.0, 100.0, 106.0, 106.0, 106.0, 106.0]
    df_dd = pd.DataFrame(
        {
            "ts_ms": ts_dd,
            "open": px_o,
            "high": np.maximum(px_o, px_c) + 0.1,
            "low": np.minimum(px_o, px_c) - 0.1,
            "close": px_c,
            "volume": np.full(n_dd, 1e5),
        }
    )
    res_dd = run_cross_sectional_kernel(
        {"DDUSDT": df_dd},
        params={"dd_throttle_pct": 5.0, "dd_throttle_scale": 0.5},
        mode="long_only",
        initial_equity=10_000.0,
        taker_fee_bps=0.5,
        slippage_bps=0.5,
        explicit_targets_by_bar={d: {"DDUSDT": 1.0} for d in range(n_dd)},
    )
    ba_dd = res_dd["bar_accounting"]
    assert ba_dd[0]["dd_throttled"] is False
    assert ba_dd[1]["dd_throttled"] is False
    assert ba_dd[2]["dd_throttled"] is True and abs(ba_dd[2]["eff_risk_scale"] - 0.5) < 1e-6
    assert ba_dd[4]["dd_throttled"] is True  # Hysteresis holds while DD is between -5% and -2.5%!
    assert ba_dd[5]["dd_throttled"] is False and abs(ba_dd[5]["eff_risk_scale"] - 1.0) < 1e-6

    # Part C: hardened vs faithful isolation in _extract_kernel_params
    spec_vt = {
        "archetype": "cross_sectional_stat_arb",
        "faithful_spec": {},
        "hardened_spec": {},
        "kernel_params": {"cross_sectional_rotational": {"target_ann_vol_pct": 10.0, "dd_throttle_pct": 5.0}},
    }
    p_h = _extract_kernel_params(spec_vt, "cross_sectional_rotational", "hardened")
    assert p_h["target_ann_vol_pct"] == 10.0
    assert p_h["dd_throttle_pct"] == 5.0
    p_f = _extract_kernel_params(spec_vt, "cross_sectional_rotational", "faithful")
    assert "target_ann_vol_pct" not in p_f
    assert "dd_throttle_pct" not in p_f
    # Explicit None opt-out in hardened_spec is respected; omitted defaults to 10.0 / 5.0
    p_h_optout = _extract_kernel_params(
        {"archetype": "cross_sectional_stat_arb", "hardened_spec": {"target_ann_vol_pct": None, "dd_throttle_pct": None}, "kernel_params": {"cross_sectional_rotational": {}}},
        "cross_sectional_rotational",
        "hardened",
    )
    assert p_h_optout["target_ann_vol_pct"] is None
    assert p_h_optout["dd_throttle_pct"] is None
    p_h_def = _extract_kernel_params(
        {"archetype": "cross_sectional_stat_arb", "hardened_spec": {}, "kernel_params": {"cross_sectional_rotational": {}}},
        "cross_sectional_rotational",
        "hardened",
    )
    assert p_h_def["target_ann_vol_pct"] == 10.0
    assert p_h_def["dd_throttle_pct"] == 5.0


# 27. v0.3.2 Upgrade 2: Short-gamma structural hardening (>=8% catastrophe stop, <=0.15 rung cap) vs tight trend CTA stop
def test_v032_short_gamma_structural_hardening_vs_trend_cta():
    t0 = 1_767_225_600_000
    step_1h = 3_600_000
    df_1h = _make_ohlcv(t0, 60, step_1h, base_px=100.0, vol=0.01, seed=27)
    positions = [
        _make_pos(k, "DIPUSDT", "LONG", t0 + k * 2 * step_1h, t0 + (k * 2 + 1) * step_1h, notional_usd=1000.0, entry_px=100.0, net_pnl=16.0)
        for k in range(10)
    ]
    bundle = LedgerBundle("sg27", "test", "acc", "src", "sha", positions=positions, market_ohlcv={"DIPUSDT": df_1h})
    forensics = {
        "headline": {"unique_symbols": 4, "long_count": 10, "short_count": 0, "median_hold_sec": 3600.0, "pyramiding_index_mean_pct": 0.0},
        "concurrency_and_exposure": {"peak_concurrent_positions": 3, "peak_gross_leverage_est": 2.0},
        "sizing_law": {"dominant_sizing_law": "constant_notional"},
        "execution_modes": {"covered_positions": 10, "passive_limit_share": 0.90, "median_maker_ratio": 0.90},
        "exit_slicing": {"market_close_share": 0.10, "positions_with_3plus_equal_market_clips": 0, "median_clips_when_sliced": 1, "median_adjacent_market_gap_sec": None},
        "ladder_and_ticks": {"median_step_pct": 0.5},
        "clock_regularity": {"dominant_utc_phase_hour": 0},
        "portfolio_waves": {"fixed_k_mode": 5},
    }
    entry_rev = {
        "sparse_candidate_rules": [],
        "direction_sleeves": {"LONG": {"enabled_in_hardened": True}, "SHORT": {"enabled_in_hardened": False}},
        "passive_anchor_tournament": {"median_near_offset_pct": 1.0, "best_anchor_model": "open_bar"},
    }
    # Small observed stop_loss_audit=4.0% would have triggered tight 3.0% stop previously!
    exit_tourn = {
        "winner": {"rule": "H1_fixed_tp", "calibrated_params": [1.6]},
        "stop_loss_audit": {"best_price_stop_pct": 4.0, "best_equity_stop_pct": 5.0},
    }

    for sg_arch in ("passive_wick_ladder", "mean_reversion_oscillator"):
        spec_sg = synthesize_faithful_vs_hardened_spec(
            bundle, forensics, {"primary_archetype": sg_arch, "runner_up_archetype": "passive_wick_ladder"}, entry_rev, exit_tourn
        )
        hs = spec_sg["hardened_spec"]
        assert 8.0 <= hs["price_stop_pct"] <= 25.0, f"{sg_arch} hardened price_stop_pct must be catastrophe stop >= 8%!"
        assert hs["margin_per_rung_cap_pct_equity"] <= 0.15
        assert hs["max_rungs_per_position"] <= 5
        assert hs["daily_drawdown_halt_pct"] == 5.0
        assert hs["per_position_equity_stop_pct"] >= 2.0
        assert "short_gamma_warning" in hs

    # Trend CTA archetype keeps tight trend stop hardening (< 8%, specifically max(3.0, 4.0 * 0.55) == 3.0)!
    spec_cta = synthesize_faithful_vs_hardened_spec(
        bundle, forensics, {"primary_archetype": "trend_momentum_breakout", "runner_up_archetype": "cross_sectional_stat_arb"}, entry_rev, exit_tourn
    )
    assert spec_cta["hardened_spec"]["price_stop_pct"] == 3.0
    assert "short_gamma_warning" not in spec_cta["hardened_spec"]


# 28. v0.3.2 Upgrade 2 Execution Proof: passive_wick_ladder survives -4.5% dip wick to hit +1.6% TP under >=8% catastrophe stop
def test_v032_passive_wick_ladder_survives_dip_wick_under_catastrophe_stop():
    t0 = 1_767_225_600_000
    step_1h = 3_600_000
    # Bar 0: flat warmup
    # Bar 1: open=100, low=99.0 -> LONG rung fills at 99.0 (1.0% offset); tp=99*1.016=100.584; old 3% SL=96.03, v0.3.2 8% SL=91.08
    # Bar 2: sharp -4.5% dip wick down to low=94.545 (pierces 3% SL 96.03, survives 8% catastrophe SL 91.08!), closes 97.5
    # Bar 3: V-shaped bounce to high=101.2 (>= 100.584 TP!)
    df_wick = pd.DataFrame(
        {
            "ts_ms": [t0 + i * step_1h for i in range(5)],
            "open": [100.0, 100.0, 99.2, 97.5, 101.0],
            "high": [100.2, 100.0, 99.5, 101.2, 101.5],
            "low": [99.8, 99.0, 94.545, 97.2, 100.8],
            "close": [100.0, 99.2, 97.5, 101.0, 101.2],
            "volume": [1000.0] * 5,
        }
    )
    base_p = {
        "directions": ["LONG"],
        "near_offset_pct": 1.0,
        "max_rungs": 1,
        "tp_pct": 1.6,
        "margin_per_rung_cap_pct_equity": 0.15,
        "equity_stop_pct": 2.0,
        "exit_order_type": "MAKER",
        "cooldown_bars": 5,
        "cooldown_after_stop_bars": 5,
    }

    # Old naive 3.0% stop gets whipsawed out at the dip wick bottom for a loss!
    res_old = run_passive_wick_ladder_kernel(
        {"WICKUSDT": df_wick},
        params={**base_p, "price_stop_pct": 3.0},
        timing="next_bar_strict",
        initial_equity=10_000.0,
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert len(res_old["sim_trades"]) == 1
    assert res_old["sim_trades"][0]["exit_reason"] == "stop_loss"
    assert res_old["sim_trades"][0]["net_pnl_usd"] < 0.0

    # v0.3.2 short-gamma catastrophe stop (>=8.0%) survives the -4.5% wick and captures +1.6% TP!
    res_new = run_passive_wick_ladder_kernel(
        {"WICKUSDT": df_wick},
        params={**base_p, "price_stop_pct": 8.0},
        timing="next_bar_strict",
        initial_equity=10_000.0,
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert len(res_new["sim_trades"]) == 1
    assert res_new["sim_trades"][0]["exit_reason"] == "take_profit"
    assert res_new["sim_trades"][0]["net_pnl_usd"] > 0.0


# 29. v0.3.3: Feasibility GREEN (LOW_RETAIL_VIABLE) + STRATEGY.md & strategy/replicate.md wiring + 10/10 check
def test_v033_feasibility_green_retail_viable_and_strategy_md_wiring(tmp_path: Path):
    import yaml

    t0 = 1_767_225_600_000
    step_1h = 3_600_000
    df_1h = _make_ohlcv(t0, 200, step_1h, base_px=100.0, vol=0.01, seed=29)
    positions = [
        _make_pos(k, "BTCUSDT", "LONG", t0 + (30 + k * 6) * step_1h, t0 + (30 + k * 6 + 4) * step_1h, notional_usd=1000.0, net_pnl=20.0)
        for k in range(20)
    ]
    for p in positions:
        p.total_fees_quote = 1.0  # normal positive retail fee paid
    bundle = LedgerBundle("green29", "binance_copy", "acc", "src", "sha", positions=positions, market_ohlcv={"BTCUSDT": df_1h})

    feas = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"headline": {"net_pnl_usd": 400.0, "all_in_net_pnl_usd": 400.0}, "execution_modes": {"median_maker_ratio": 0.4, "covered_positions": 20}},
        markout={},
        decomp={},
        botness={"verdict": "LIKELY_PROGRAMMATIC_BOT", "bot_score": 78.0, "primary_archetype": "trend_momentum_breakout"},
        obs={"verdict": "OBSERVABLE", "best_roc_auc": 0.72, "microstructure_spread_capture_unreplicable": False, "sub_bar_blind_spot": {"triggered": False}, "warnings": []},
        universe_audit={"warnings": []},
    )
    assert feas["tier"] == "LOW_RETAIL_VIABLE"
    assert feas["traffic_light"] == "GREEN"
    assert feas["requires_user_confirmation"] is False
    assert feas["barriers"] == []
    assert feas["barrier_codes"] == []

    # Full dissect wires feasibility into STRATEGY.md frontmatter, Top-Line Verdict, strategy/replicate.md & passes 10/10 check!
    out_dir = tmp_path / "pkg_green29"
    res = dissect_bundle(bundle, out_dir, seed=42)
    assert "feasibility" in res
    assert validate_strategy_package(out_dir)["ok"] is True

    s_md = (out_dir / "STRATEGY.md").read_text(encoding="utf-8")
    fm = yaml.safe_load(s_md.split("\n---\n", 1)[0][4:])
    assert "feasibility" in fm
    assert set(fm["feasibility"].keys()) >= {"tier", "traffic_light", "requires_user_confirmation", "barrier_codes"}
    assert "Feasibility & Barrier Gate" in s_md
    rep_md = (out_dir / "strategy" / "replicate.md").read_text(encoding="utf-8")
    assert "## Feasibility, Data Granularity & Infrastructure Barriers" in rep_md


# 30. v0.3.3: Feasibility YELLOW (SUB_MINUTE_LATENCY_BARRIER & MISSING_REQUIRED_DATA) + lockbox freeze does NOT block YELLOW
def test_v033_feasibility_yellow_sub_minute_and_missing_data(tmp_path: Path):
    t0 = 1_767_225_600_000
    step_1m = 60_000
    df_1m = _make_ohlcv(t0, 200, step_1m, base_px=100.0, vol=0.005, seed=30)

    # Case A: 55% holds < 60s (e.g. 30s), low maker share (0.25) -> YELLOW SUB_MINUTE_LATENCY_BARRIER!
    sub_pos = []
    for k in range(20):
        ot = t0 + (20 + k * 5) * step_1m
        hold_ms = 30_000 if k < 11 else 300_000
        p = _make_pos(k, "FASTUSDT", "LONG", ot, ot + hold_ms, notional_usd=1000.0, net_pnl=10.0)
        p.total_fees_quote = 0.5
        sub_pos.append(p)
    b_sub = LedgerBundle("sub30", "binance_copy", "acc", "src", "sha", positions=sub_pos, market_ohlcv={"FASTUSDT": df_1m})
    f_sub = compute_feasibility_and_barriers(
        b_sub,
        forensics={"headline": {"net_pnl_usd": 200.0}, "execution_modes": {"median_maker_ratio": 0.25, "covered_positions": 20}},
        markout={},
        decomp={},
        botness={"verdict": "LIKELY_PROGRAMMATIC_BOT", "bot_score": 72.0, "primary_archetype": "momentum_breakout"},
        obs={"verdict": "OBSERVABLE_ENTRY_SUB_BAR_EXECUTION", "microstructure_spread_capture_unreplicable": False, "sub_bar_blind_spot": {"triggered": True}, "warnings": ["SUB_BAR_EXECUTION_BLIND_SPOT"]},
        universe_audit={"warnings": []},
    )
    assert f_sub["tier"] == "MEDIUM_NEEDS_TICK_DATA"
    assert f_sub["traffic_light"] == "YELLOW"
    assert f_sub["requires_user_confirmation"] is True
    assert "SUB_MINUTE_LATENCY_BARRIER" in f_sub["barrier_codes"]
    br0 = f_sub["barriers"][0]
    for k_req in ("code", "severity", "metric_evidence", "free_data_option", "infra_requirement", "user_action"):
        assert k_req in br0 and br0[k_req]

    # Case B: Missing OHLCV (NO_OHLCV_DATA) -> YELLOW MISSING_REQUIRED_DATA (does NOT prematurely mark BLACK discretionary!)
    b_nodata = LedgerBundle("nodata30", "binance_copy", "acc", "src", "sha", positions=sub_pos[11:], market_ohlcv={})
    f_nodata = compute_feasibility_and_barriers(
        b_nodata,
        forensics={"headline": {"net_pnl_usd": 90.0}, "execution_modes": {"covered_positions": 0}},
        markout={},
        decomp={},
        botness={"verdict": "DISCRETIONARY_NO_BOT_FINGERPRINT", "bot_score": 25.0, "primary_archetype": "discretionary_or_unobservable"},
        obs={"verdict": "NO_OHLCV_DATA", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert f_nodata["tier"] == "MEDIUM_NEEDS_TICK_DATA"
    assert f_nodata["traffic_light"] == "YELLOW"
    assert f_nodata["requires_user_confirmation"] is True
    assert "MISSING_REQUIRED_DATA" in f_nodata["barrier_codes"]

    # Case C: YELLOW (EXPOST_UNIVERSE_SURVIVORSHIP_BIAS on XS) does NOT block `lockbox freeze`!
    d_yel = tmp_path / "lb_yellow"
    d_yel.mkdir()
    clean_spec = {"archetype": "cross_sectional_stat_arb", "hardened_spec": {"enabled_directions": ["LONG"]}}
    (d_yel / "strategy_spec.json").write_text(json.dumps(clean_spec), encoding="utf-8")
    (d_yel / "forensics.json").write_text(
        json.dumps(
            {
                "fingerprint": {"source_sha256": "abc"},
                "feasibility": {"tier": "MEDIUM_NEEDS_TICK_DATA", "traffic_light": "YELLOW", "barrier_codes": ["MISSING_REQUIRED_DATA"]},
            }
        ),
        encoding="utf-8",
    )
    rep_ok = d_yel / "rep_ok.json"
    rep_ok.write_text(
        json.dumps({"headline": {"roi_pct": 12.0}, "dsr": {"underpowered_track_record": False}, "quarterly_stability": [{"roi_pct": 4.0}]}),
        encoding="utf-8",
    )
    assert cli_main(["lockbox", "freeze", str(d_yel), "--replication-report", str(rep_ok)]) == 0
    assert (d_yel / "lockbox_freeze.json").exists()


# 31. v0.3.3: Feasibility RED institutional barriers (external feed, VIP rebate, L2 maker) + lockbox freeze exit-2 refusal
def test_v033_feasibility_red_institutional_barriers_and_lockbox_refusal(tmp_path: Path):
    t0 = 1_767_225_600_000
    step_1h = 3_600_000
    df_1h = _make_ohlcv(t0, 120, step_1h, base_px=100.0, vol=0.01, seed=31)
    base_pos = [
        _make_pos(k, "MKTUSDT", "LONG", t0 + (20 + k * 4) * step_1h, t0 + (20 + k * 4 + 2) * step_1h, notional_usd=1000.0, net_pnl=10.0)
        for k in range(15)
    ]

    # Case A: EXTERNAL_FEED_BARRIER for venue == "polymarket"
    b_pm = LedgerBundle("pm31", "polymarket", "0xabc", "src", "sha", positions=base_pos, market_ohlcv={"MKTUSDT": df_1h})
    f_pm = compute_feasibility_and_barriers(
        b_pm,
        forensics={"headline": {"net_pnl_usd": 150.0}, "execution_modes": {"covered_positions": 15}},
        markout={},
        decomp={},
        botness={"verdict": "LIKELY_PROGRAMMATIC_BOT", "bot_score": 70.0, "primary_archetype": "prediction_directional_sharp"},
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert f_pm["tier"] == "HIGH_INSTITUTIONAL_BARRIER"
    assert f_pm["traffic_light"] == "RED"
    assert f_pm["requires_user_confirmation"] is True
    assert "EXTERNAL_FEED_BARRIER" in f_pm["barrier_codes"]

    # Case B: VIP_REBATE_DEPENDENCY_BARRIER via negative net fees >= 15% of net PnL
    reb_pos = [
        _make_pos(k, "MKTUSDT", "LONG", t0 + (20 + k * 4) * step_1h, t0 + (20 + k * 4 + 2) * step_1h, notional_usd=1000.0, net_pnl=10.0)
        for k in range(15)
    ]
    for p in reb_pos:
        p.total_fees_quote = -2.5  # -$37.50 net fee = +$37.50 maker rebate = 25% of $150 net PnL!
    b_reb = LedgerBundle("reb31", "binance_copy", "acc", "src", "sha", positions=reb_pos, market_ohlcv={"MKTUSDT": df_1h})
    f_reb = compute_feasibility_and_barriers(
        b_reb,
        forensics={"headline": {"net_pnl_usd": 150.0, "all_in_net_pnl_usd": 150.0}, "execution_modes": {"covered_positions": 15}},
        markout={},
        decomp={},
        botness={"verdict": "LIKELY_PROGRAMMATIC_BOT", "bot_score": 80.0, "primary_archetype": "passive_wick_ladder"},
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert f_reb["tier"] == "HIGH_INSTITUTIONAL_BARRIER"
    assert f_reb["traffic_light"] == "RED"
    assert "VIP_REBATE_DEPENDENCY_BARRIER" in f_reb["barrier_codes"]
    assert f_reb["metrics_snapshot"]["rebate_share_of_pnl"] >= 0.24

    # Case C: L2_QUEUE_PRIORITY_MAKER_BARRIER (pct_hold_lt_60s >= 50% and maker_share >= 80%)
    hft_pos = [
        _make_pos(k, "MKTUSDT", "LONG", t0 + (20 + k * 2) * 60_000, t0 + (20 + k * 2) * 60_000 + 20_000, notional_usd=1000.0, net_pnl=1.0)
        for k in range(15)
    ]
    b_l2 = LedgerBundle("l2_31", "binance_copy", "acc", "src", "sha", positions=hft_pos, market_ohlcv={"MKTUSDT": df_1h})
    f_l2 = compute_feasibility_and_barriers(
        b_l2,
        forensics={"headline": {"net_pnl_usd": 15.0}, "execution_modes": {"median_maker_ratio": 0.92, "covered_positions": 15}},
        markout={},
        decomp={},
        botness={"verdict": "CONFIRMED_PROGRAMMATIC_BOT", "bot_score": 90.0, "primary_archetype": "passive_wick_ladder"},
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert f_l2["tier"] == "HIGH_INSTITUTIONAL_BARRIER"
    assert f_l2["traffic_light"] == "RED"
    assert "L2_QUEUE_PRIORITY_MAKER_BARRIER" in f_l2["barrier_codes"]

    # Case D: `lockbox freeze` refuses RED `HIGH_INSTITUTIONAL_BARRIER` (exit 2, zero files) unless `--force-override-governance`!
    d_red = tmp_path / "lb_red"
    d_red.mkdir()
    clean_spec = {"archetype": "passive_wick_ladder", "hardened_spec": {"enabled_directions": ["LONG"]}}
    (d_red / "strategy_spec.json").write_text(json.dumps(clean_spec), encoding="utf-8")
    (d_red / "forensics.json").write_text(
        json.dumps({"fingerprint": {"source_sha256": "abc"}, "feasibility": f_pm}),
        encoding="utf-8",
    )
    rep_ok = d_red / "rep_ok.json"
    rep_ok.write_text(
        json.dumps({"headline": {"roi_pct": 15.0}, "dsr": {"underpowered_track_record": False}, "quarterly_stability": [{"roi_pct": 5.0}]}),
        encoding="utf-8",
    )
    assert cli_main(["lockbox", "freeze", str(d_red), "--replication-report", str(rep_ok)]) == 2
    assert not (d_red / "lockbox_freeze.json").exists()
    # Even --allow-underpowered-research-freeze cannot bypass HIGH_INSTITUTIONAL_BARRIER!
    assert cli_main(["lockbox", "freeze", str(d_red), "--replication-report", str(rep_ok), "--allow-underpowered-research-freeze"]) == 2
    assert not (d_red / "lockbox_freeze.json").exists()
    # Explicit --force-override-governance succeeds and records HIGH_INSTITUTIONAL_BARRIER warning!
    assert cli_main(["lockbox", "freeze", str(d_red), "--replication-report", str(rep_ok), "--force-override-governance"]) == 0
    fz_red = json.loads((d_red / "lockbox_freeze.json").read_text(encoding="utf-8"))
    assert "HIGH_INSTITUTIONAL_BARRIER" in fz_red["governance_warnings"]


# 32. v0.3.3: Feasibility BLACK (REJECTED_DISCRETIONARY) + strictly causal shift(1) ret_1d/ret_3d & 6-symbol Layer B XS audit
def test_v033_feasibility_black_discretionary_and_causal_ret1d_ret3d_xs(tmp_path: Path):
    t0 = 1_767_225_600_000
    day_ms = 86_400_000
    n_days = 32

    # Part A: BLACK discretionary book WITH OHLCV -> REJECTED_DISCRETIONARY!
    df_d = _make_ohlcv(t0, n_days, day_ms, base_px=100.0, vol=0.015, seed=32)
    disc_pos = [
        _make_pos(k, "BTCUSDT", "LONG", t0 + (5 + k * 2) * day_ms, t0 + (6 + k * 2) * day_ms, notional_usd=1000.0, net_pnl=5.0)
        for k in range(10)
    ]
    b_disc = LedgerBundle("disc32", "binance_copy", "acc", "src", "sha", positions=disc_pos, market_ohlcv={"BTCUSDT": df_d})
    f_disc = compute_feasibility_and_barriers(
        b_disc,
        forensics={"headline": {"net_pnl_usd": 50.0}, "execution_modes": {"covered_positions": 10}},
        markout={},
        decomp={},
        botness={"verdict": "DISCRETIONARY_NO_BOT_FINGERPRINT", "bot_score": 18.0, "primary_archetype": "discretionary_or_unobservable"},
        obs={"verdict": "UNOBSERVABLE_DO_NOT_AUTOMATE", "best_roc_auc": 0.50, "warnings": []},
        universe_audit={"warnings": []},
    )
    assert f_disc["tier"] == "REJECTED_DISCRETIONARY"
    assert f_disc["traffic_light"] == "BLACK"
    assert f_disc["requires_user_confirmation"] is True
    assert "DISCRETIONARY_OR_UNOBSERVABLE_STRATEGY" in f_disc["barrier_codes"]

    # Also verify pure UNOBSERVABLE_DO_NOT_AUTOMATE (even if botness looks systematic, no RED/YELLOW barriers) -> BLACK!
    f_unobs = compute_feasibility_and_barriers(
        b_disc,
        forensics={"headline": {"net_pnl_usd": 50.0}, "execution_modes": {"covered_positions": 10}},
        markout={},
        decomp={},
        botness={"verdict": "LIKELY_PROGRAMMATIC_BOT", "bot_score": 70.0, "primary_archetype": "trend_momentum_breakout"},
        obs={"verdict": "UNOBSERVABLE_DO_NOT_AUTOMATE", "best_roc_auc": 0.51, "warnings": []},
        universe_audit={"warnings": []},
    )
    assert f_unobs["tier"] == "REJECTED_DISCRETIONARY"
    assert f_unobs["traffic_light"] == "BLACK"

    # Part B: Strictly causal shift(1) invariance for `ret_1d` and `ret_3d` + 6-symbol Layer B XS audit!
    n_xs_days = 45
    mkt_6: dict[str, pd.DataFrame] = {}
    for k in range(6):
        sym = f"S{k}USDT"
        mkt_6[sym] = _make_ohlcv(t0, n_xs_days, day_ms, base_px=100.0 + 5.0 * k, drift=0.002 * (k - 2), vol=0.03, seed=320 + k)

    panel_orig = build_causal_universe_panel(mkt_6, top_n=6, vol_lookback_days=5.0, min_history_days=3.0, shift_bars=1)
    mkt_6_mut = {}
    t_mut = t0 + 15 * day_ms
    for sym, df in mkt_6.items():
        dm = df.copy()
        dm.loc[dm["ts_ms"] >= t_mut, ["open", "high", "low", "close"]] *= 3.0
        mkt_6_mut[sym] = dm
    panel_mut = build_causal_universe_panel(mkt_6_mut, top_n=6, vol_lookback_days=5.0, min_history_days=3.0, shift_bars=1)

    for fname in ("ret_1d", "ret_3d"):
        sc_o, _ = compute_causal_xs_factor_panel(panel_orig, factor_name=fname)
        sc_m, _ = compute_causal_xs_factor_panel(panel_mut, factor_name=fname)
        # Row 15 (timestamp t_mut) MUST be bit-for-bit identical because ret_1d/ret_3d use strictly c_lag = close.shift(1)!
        pd.testing.assert_frame_equal(sc_o.iloc[:16], sc_m.iloc[:16])
        assert sc_o.iloc[15].notna().all()

    # 6-symbol (<10!) L/S portfolio driven by `ret_1d` MUST run Layer B (`n_factors_tested == 8`) and rank `ret_1d` #1!
    sc_1d, _ = compute_causal_xs_factor_panel(panel_orig, factor_name="ret_1d")
    xs_pos: list[CanonicalPosition] = []
    pid = 0
    for d in range(10, 42):
        row_s = sc_1d.iloc[d].dropna().sort_values(ascending=False)
        top2 = row_s.index[:2].tolist()
        bot2 = row_s.index[-2:].tolist()
        ot = t0 + d * day_ms
        for s in top2:
            xs_pos.append(_make_pos(pid, s, "LONG", ot, ot + day_ms - 60_000, net_pnl=10.0))
            pid += 1
        for s in bot2:
            xs_pos.append(_make_pos(pid, s, "SHORT", ot, ot + day_ms - 60_000, net_pnl=10.0))
            pid += 1

    mkt_6_dir = tmp_path / "mkt_6"
    mkt_6_dir.mkdir()
    for sym, df in mkt_6.items():
        df.to_csv(mkt_6_dir / f"{sym}.csv.gz", index=False, compression="gzip")

    b_xs6 = LedgerBundle("xs6_32", "binance_copy", "acc", "src", "sha", positions=xs_pos, market_ohlcv=mkt_6)
    doc6 = run_gap_diagnosis(
        tmp_path,
        market_dir=mkt_6_dir,
        dev_start=t0 + 10 * day_ms,
        dev_end=t0 + 42 * day_ms,
        out_dir=tmp_path / "gap_xs6",
        bundle_override=b_xs6,
        rebalance_hour_utc=0,
    )
    assert doc6["xs_overlap_audit"] is not None
    assert doc6["xs_overlap_audit"]["applicable"] is True
    assert doc6["xs_overlap_audit"]["n_factors_tested"] >= 8
    assert doc6["xs_overlap_audit"]["best_factor"] == "ret_1d"
    assert doc6["xs_overlap_audit"]["best_topk_overlap"] >= 0.95




