"""Unit, regression & causal canary tests for rea-quant v0.5.1 upgrades (`C-01`..`C-05`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import rea_quant
from rea_quant.forensics.execution import run_execution_forensics
from rea_quant.forensics.feasibility import compute_feasibility_and_barriers
from rea_quant.ingest import market_data as mkt_mod
from rea_quant.ingest.hyperliquid import load_hyperliquid_dir
from rea_quant.ingest.polymarket import load_polymarket_dir
from rea_quant.ingest.reconstruct import reconstruct_round_trips_from_fills
from rea_quant.reverse.kernels.cross_sectional import (
    compute_causal_xs_factor_panel,
    run_cross_sectional_kernel,
)
from rea_quant.reverse.observability import _compute_sub_bar_blind_spot, run_observability_ceiling
from rea_quant.reverse.replicate import run_replication
from rea_quant.schema import CanonicalFill, CanonicalPosition, LedgerBundle, make_canonical_id


def _make_ohlcv_df(
    start_ts_ms: int,
    n: int,
    bar_ms: int = 86_400_000,
    closes: np.ndarray | None = None,
    quote_vol: float | np.ndarray = 1_000_000.0,
    spread_pct: float = 0.005,
) -> pd.DataFrame:
    ts = start_ts_ms + np.arange(n, dtype=np.int64) * bar_ms
    c = np.full(n, 100.0, dtype=float) if closes is None else np.asarray(closes, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    hi = np.maximum(o, c) * (1.0 + spread_pct)
    lo = np.minimum(o, c) * (1.0 - spread_pct)
    qv = np.full(n, float(quote_vol), dtype=float) if np.ndim(quote_vol) == 0 else np.asarray(quote_vol, dtype=float)
    vol = qv / np.maximum(c, 1e-9)
    df = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": o,
            "high": hi,
            "low": lo,
            "close": c,
            "volume": vol,
            "quote_volume": qv,
        }
    )
    df.attrs["bar_interval_sec"] = bar_ms / 1000.0
    df.attrs["series_type"] = "ohlcv"
    return df


def _make_pos(
    rt_id: str,
    symbol: str,
    open_ts_ms: int,
    close_ts_ms: int | None,
    direction: str = "LONG",
    status: str = "CLOSED",
    net_pnl: float = 25.0,
    fee: float = 1.0,
    maker_ratio: float | None = 0.0,
    flags: list[str] | None = None,
) -> CanonicalPosition:
    hold = ((close_ts_ms - open_ts_ms) / 1000.0) if close_ts_ms is not None else None
    return CanonicalPosition(
        round_trip_id=rt_id,
        venue="hyperliquid",
        account_id="acc",
        asset_class="crypto_perp",
        canonical_symbol=symbol,
        raw_symbol=symbol,
        direction=direction,
        status=status,
        open_ts_ms=open_ts_ms,
        close_ts_ms=close_ts_ms,
        hold_duration_sec=hold,
        entry_order_count=1,
        exit_order_count=1 if close_ts_ms is not None else 0,
        raw_fill_count=2,
        max_qty=10.0,
        total_entry_qty=10.0,
        total_exit_qty=10.0 if close_ts_ms is not None else 0.0,
        avg_entry_price=100.0,
        initial_entry_price=100.0,
        avg_exit_price=102.5 if close_ts_ms is not None else None,
        peak_notional_usd=1_000.0,
        gross_pnl_quote=net_pnl + fee,
        total_fees_quote=fee,
        total_funding_quote=0.0,
        net_pnl_quote=net_pnl,
        return_pct_unlev=net_pnl / 1_000.0,
        maker_ratio=maker_ratio,
        flags=list(flags or []),
    )


# ---------------------------------------------------------------------------
# C-01: RFC-OBS-TRUNC-RED-08 (truncated-open exclusion + TAKER vs MAKER L2 gate)
# ---------------------------------------------------------------------------


def test_c01_truncated_open_exclusion_and_taker_vs_maker_l2_gate() -> None:
    t0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
    h_ms = 3_600_000
    df_1h = _make_ohlcv_df(t0, 200, bar_ms=h_ms)

    # 9 clean 4h-hold positions + 1 mid_position_truncated_open (5s fake hold!) + 1 truncated_start_carry_in (10s fake hold!)
    positions = [
        _make_pos(f"ok_{i}", "BTCUSDT", t0 + (10 + i * 8) * h_ms, t0 + (14 + i * 8) * h_ms, net_pnl=10.0, fee=1.0, maker_ratio=0.0)
        for i in range(9)
    ]
    positions.append(
        _make_pos(
            "trunc_hl",
            "BTCUSDT",
            t0 + 2 * h_ms,
            t0 + 2 * h_ms + 5_000,
            net_pnl=500.0,
            fee=7.0,
            maker_ratio=0.0,
            flags=["mid_position_truncated_open"],
        )
    )
    positions.append(
        _make_pos(
            "trunc_poly",
            "BTCUSDT",
            t0 + 4 * h_ms,
            t0 + 4 * h_ms + 10_000,
            net_pnl=300.0,
            fee=3.0,
            maker_ratio=0.0,
            flags=["truncated_start_carry_in"],
        )
    )

    bundle = LedgerBundle(
        name="trunc_test",
        venue="hyperliquid",
        account_id="acc",
        source_path=".",
        source_sha256="sha",
        positions=positions,
        market_ohlcv={"BTCUSDT": df_1h},
    )

    sub_bar = _compute_sub_bar_blind_spot(bundle, med_bar_sec=3600.0)
    assert sub_bar["excluded_truncated_positions"] == 2
    assert sub_bar["evaluated_positions"] == 9
    assert sub_bar["sub_bar_hold_share"] == 0.0
    assert sub_bar["pct_hold_lt_60s"] == 0.0
    assert sub_bar["triggered"] is False

    # Feasibility keeps truncated opens in realized PnL/fee totals while excluding from hold-duration metrics!
    feas_clean = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution_modes": {"median_maker_ratio": 0.0, "covered_positions": 11}},
        markout={},
        decomp={},
        botness={"bot_score": 65.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "trend_momentum_breakout"},
        obs={
            "verdict": "OBSERVABLE",
            "microstructure_spread_capture_unreplicable": False,
            "microstructure_gate": {"triggered": False, "mm_scalper_trigger": False},
            "sub_bar_blind_spot": sub_bar,
            "warnings": [],
        },
        universe_audit={"warnings": []},
    )
    assert feas_clean["traffic_light"] == "GREEN"
    assert feas_clean["metrics_snapshot"]["closed_positions"] == 11
    assert feas_clean["metrics_snapshot"]["excluded_truncated_positions"] == 2
    assert feas_clean["metrics_snapshot"]["pct_hold_lt_60s"] == 0.0
    assert feas_clean["metrics_snapshot"]["median_hold_sec"] == pytest.approx(14_400.0)
    # Realized fee total includes the 2 truncated positions: 9*1 + 7 + 3 = 19.0
    assert feas_clean["metrics_snapshot"]["net_fee_usd"] == pytest.approx(19.0)

    # TAKER vs MAKER separation on `obs_micro=True` without `mm_scalper_trigger`:
    obs_micro_subbar = {
        "verdict": "OBSERVABLE_ENTRY_SUB_BAR_EXECUTION",
        "microstructure_spread_capture_unreplicable": True,
        "microstructure_gate": {"triggered": True, "sub_bar_trigger": True, "mm_scalper_trigger": False},
        "sub_bar_blind_spot": {"triggered": False, "coarse_bar_sub_bar_hold": False},
        "warnings": ["MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE"],
    }

    # Case A: Pure TAKER (maker_share=0.10 < 0.50) -> routes to YELLOW / SUB_MINUTE_LATENCY_BARRIER (NOT RED!)
    feas_taker = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution_modes": {"median_maker_ratio": 0.10, "covered_positions": 11}},
        markout={},
        decomp={},
        botness={"bot_score": 65.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "trend_momentum_breakout"},
        obs=obs_micro_subbar,
        universe_audit={"warnings": []},
    )
    assert feas_taker["traffic_light"] == "YELLOW"
    assert "SUB_MINUTE_LATENCY_BARRIER" in feas_taker["barrier_codes"]
    assert "L2_QUEUE_PRIORITY_MAKER_BARRIER" not in feas_taker["barrier_codes"]

    # Case B: MAKER (maker_share=0.85 >= 0.50) -> stays RED / L2_QUEUE_PRIORITY_MAKER_BARRIER!
    feas_maker = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution_modes": {"median_maker_ratio": 0.85, "covered_positions": 11}},
        markout={},
        decomp={},
        botness={"bot_score": 70.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "passive_wick_ladder"},
        obs=obs_micro_subbar,
        universe_audit={"warnings": []},
    )
    assert feas_maker["traffic_light"] == "RED"
    assert "L2_QUEUE_PRIORITY_MAKER_BARRIER" in feas_maker["barrier_codes"]

    # Case C: Unobserved maker share (maker_share is None) + obs_micro=True -> conservative RED!
    feas_none_mk = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution_modes": {"median_maker_ratio": None, "covered_positions": 0}},
        markout={},
        decomp={},
        botness={"bot_score": 65.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "passive_wick_ladder"},
        obs=obs_micro_subbar,
        universe_audit={"warnings": []},
    )
    assert feas_none_mk["traffic_light"] == "RED"
    assert "L2_QUEUE_PRIORITY_MAKER_BARRIER" in feas_none_mk["barrier_codes"]

    # Case D: mm_scalper_trigger=True -> ALWAYS RED even if maker_share < 0.50!
    obs_mm = dict(obs_micro_subbar, microstructure_gate={"triggered": True, "mm_scalper_trigger": True})
    feas_mm = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution_modes": {"median_maker_ratio": 0.20, "covered_positions": 11}},
        markout={},
        decomp={},
        botness={"bot_score": 75.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "grid_market_making"},
        obs=obs_mm,
        universe_audit={"warnings": []},
    )
    assert feas_mm["traffic_light"] == "RED"
    assert "L2_QUEUE_PRIORITY_MAKER_BARRIER" in feas_mm["barrier_codes"]


# ---------------------------------------------------------------------------
# C-02: RFC-RECON-PARTIAL-EOF-09 + Polymarket & Hyperliquid companion regressions
# ---------------------------------------------------------------------------


def test_c02_partial_eof_status_and_polymarket_hl_companion_regressions(tmp_path: Path) -> None:
    t0 = 1_735_689_600_000
    h_ms = 3_600_000

    # 1. Pure open (no exit fills) stays OPEN; partially trimmed EOF becomes PARTIALLY_CLOSED!
    fills = [
        CanonicalFill(
            canonical_fill_id="f_open_only",
            venue="hyperliquid",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="ETH",
            canonical_symbol="ETHUSDT",
            event_type="TRADE",
            side="BUY",
            order_type="MARKET",
            timestamp_ms=t0,
            qty=5.0,
            price=2000.0,
            notional_quote=10_000.0,
            liquidity_role="TAKER",
            seq_tiebreaker=0,
        ),
        CanonicalFill(
            canonical_fill_id="f_part_e",
            venue="hyperliquid",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="BTC",
            canonical_symbol="BTCUSDT",
            event_type="TRADE",
            side="BUY",
            order_type="MARKET",
            timestamp_ms=t0,
            qty=10.0,
            price=100.0,
            notional_quote=1_000.0,
            liquidity_role="TAKER",
            seq_tiebreaker=1,
        ),
        CanonicalFill(
            canonical_fill_id="f_part_x",
            venue="hyperliquid",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="BTC",
            canonical_symbol="BTCUSDT",
            event_type="TRADE",
            side="SELL",
            order_type="MARKET",
            timestamp_ms=t0 + h_ms,
            qty=6.0,
            price=125.0,
            notional_quote=750.0,
            fee_quote=1.0,
            liquidity_role="TAKER",
            seq_tiebreaker=2,
        ),
    ]
    _, pos_list = reconstruct_round_trips_from_fills(fills)
    by_sym = {p.canonical_symbol: p for p in pos_list}
    assert by_sym["ETHUSDT"].status == "OPEN"
    assert "partially_closed" not in by_sym["ETHUSDT"].flags
    assert by_sym["BTCUSDT"].status == "PARTIALLY_CLOSED"
    assert "partially_closed" in by_sym["BTCUSDT"].flags
    assert by_sym["BTCUSDT"].close_ts_ms is None
    assert by_sym["BTCUSDT"].hold_duration_sec is None
    assert by_sym["BTCUSDT"].gross_pnl_quote == pytest.approx(150.0)
    assert by_sym["BTCUSDT"].net_pnl_quote == pytest.approx(149.0)

    # Forensics surfaces partially_closed_positions & partially_closed_pnl_usd, and excludes from closed MAE/MFE!
    df_btc = _make_ohlcv_df(t0, 20, bar_ms=h_ms)
    b_pc = LedgerBundle("pc", "hyperliquid", "acc", ".", "sha", fills=fills, positions=pos_list, market_ohlcv={"BTCUSDT": df_btc})
    f_pc = run_execution_forensics(b_pc)
    assert f_pc["headline"]["closed_positions"] == 0
    assert f_pc["headline"]["partially_closed_positions"] == 1
    assert f_pc["headline"]["partially_closed_pnl_usd"] == pytest.approx(149.0)
    assert f_pc["mae_mfe"]["median_mae_pct"] is None
    assert f_pc["mae_mfe"]["median_mfe_pct"] is None

    # 2. Companion regression A: Polymarket partially-trimmed unredeemed loser & resolved winner MUST still settle!
    poly_dir = tmp_path / "poly_partial"
    poly_dir.mkdir()
    t_sec = t0 // 1000
    (poly_dir / "poly_meta.json").write_text(json.dumps({"wallet": "0xtestpoly"}), encoding="utf-8")
    (poly_dir / "poly_activity.json").write_text(
        json.dumps(
            [
                # Loser token: bought 100 @ 0.40, trimmed 40 @ 0.50, 60 left unredeemed at $0.00!
                {"type": "TRADE", "side": "BUY", "token_id": "tok_lose", "slug": "evt-lose", "outcome": "Yes", "size": 100, "price": 0.40, "timestamp": t_sec},
                {"type": "TRADE", "side": "SELL", "token_id": "tok_lose", "slug": "evt-lose", "outcome": "Yes", "size": 40, "price": 0.50, "timestamp": t_sec + 600},
                # Winner token: bought 100 @ 0.60, trimmed 30 @ 0.70, 70 left redeemable at $1.00!
                {"type": "TRADE", "side": "BUY", "token_id": "tok_win", "slug": "evt-win", "outcome": "Yes", "size": 100, "price": 0.60, "timestamp": t_sec + 1200},
                {"type": "TRADE", "side": "SELL", "token_id": "tok_win", "slug": "evt-win", "outcome": "Yes", "size": 30, "price": 0.70, "timestamp": t_sec + 1800},
            ]
        ),
        encoding="utf-8",
    )
    (poly_dir / "poly_positions.json").write_text(
        json.dumps(
            [
                {"token_id": "tok_lose", "status": "REDEEMABLE", "current_price": 0.0, "redeemable": True, "last_event_at": t_sec + 7200},
                {"token_id": "tok_win", "status": "REDEEMABLE", "current_price": 1.0, "redeemable": True, "last_event_at": t_sec + 7200},
            ]
        ),
        encoding="utf-8",
    )
    pb = load_polymarket_dir(poly_dir, name="poly_partial")
    p_by_tok = {p.raw_symbol: p for p in pb.positions}
    assert p_by_tok["tok_lose"].status == "EXPIRED_WORTHLESS"
    assert "unredeemed_expired_loser" in p_by_tok["tok_lose"].flags
    assert p_by_tok["tok_win"].status == "CLOSED"
    assert "resolved_unredeemed_winner" in p_by_tok["tok_win"].flags
    assert pb.metadata["reconcile_summary"]["unredeemed_losers_settled_count"] == 1
    assert pb.metadata["reconcile_summary"]["resolved_winners_settled_count"] == 1

    # 3. Companion regression B: Hyperliquid partially-trimmed spot withdrawal MUST still close as TRANSFERRED_OUT!
    hl_dir = tmp_path / "hl_spot_partial"
    hl_dir.mkdir()
    addr = "0x1111111111111111111111111111111111111111"
    (hl_dir / "hl_meta.json").write_text(json.dumps({"address": addr}), encoding="utf-8")
    (hl_dir / "hl_fills.json").write_text(
        json.dumps(
            [
                {"coin": "@107", "side": "B", "px": "20.0", "sz": "10.0", "time": t0, "fee": "0.0", "tid": 1, "oid": 1, "crossed": True},
                {"coin": "@107", "side": "A", "px": "22.0", "sz": "4.0", "time": t0 + 600_000, "fee": "0.0", "tid": 2, "oid": 2, "crossed": True},
            ]
        ),
        encoding="utf-8",
    )
    (hl_dir / "hl_ledger_updates.json").write_text(
        json.dumps(
            [
                {
                    "time": t0 + 1_200_000,
                    "delta": {
                        "type": "spotTransfer",
                        "user": addr,
                        "destination": "0x2222222222222222222222222222222222222222",
                        "token": "HYPE",
                        "amount": "6.0",
                        "usdcValue": "132.0",
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    hlb = load_hyperliquid_dir(hl_dir, name="hl_spot_partial")
    assert len(hlb.positions) == 1
    assert hlb.positions[0].status == "TRANSFERRED_OUT"
    assert "spot_transferred_out" in hlb.positions[0].flags


# ---------------------------------------------------------------------------
# C-03: RFC-MKT-HL-BENCH-FUNDING-10 (HL -> Binance UM funding fallback + guards)
# ---------------------------------------------------------------------------


def test_c03_hl_funding_binance_fallback_cutoff_and_hip3_spot_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day0 = 1_735_689_600_000
    h_ms = 3_600_000
    cutoff_ms = day0 + 12 * h_ms

    # Ledger has native HL perp (ETH), HIP-3 perp (XYZ:EWY / raw xyz:EWY), and HL spot (@151);
    # benchmark="BTCUSDT" is appended automatically and lacks HL native funding!
    positions = [
        _make_pos("p_eth", "ETH", day0, day0 + 4 * h_ms),
        CanonicalPosition(
            round_trip_id="p_hip3",
            venue="hyperliquid",
            account_id="acc",
            asset_class="hip3_perp",
            canonical_symbol="XYZ:EWY",
            raw_symbol="xyz:EWY",
            direction="LONG",
            status="CLOSED",
            open_ts_ms=day0,
            close_ts_ms=day0 + 4 * h_ms,
            hold_duration_sec=14_400.0,
            entry_order_count=1,
            exit_order_count=1,
            raw_fill_count=2,
            max_qty=1.0,
            total_entry_qty=1.0,
            total_exit_qty=1.0,
            avg_entry_price=100.0,
            initial_entry_price=100.0,
            avg_exit_price=101.0,
            peak_notional_usd=100.0,
            gross_pnl_quote=1.0,
            total_fees_quote=0.0,
            total_funding_quote=0.0,
            net_pnl_quote=1.0,
            return_pct_unlev=0.01,
        ),
        CanonicalPosition(
            round_trip_id="p_spot",
            venue="hyperliquid",
            account_id="acc",
            asset_class="crypto_spot",
            canonical_symbol="@151",
            raw_symbol="@151",
            direction="LONG",
            status="CLOSED",
            open_ts_ms=day0,
            close_ts_ms=day0 + 4 * h_ms,
            hold_duration_sec=14_400.0,
            entry_order_count=1,
            exit_order_count=1,
            raw_fill_count=2,
            max_qty=1.0,
            total_entry_qty=1.0,
            total_exit_qty=1.0,
            avg_entry_price=10.0,
            initial_entry_price=10.0,
            avg_exit_price=11.0,
            peak_notional_usd=10.0,
            gross_pnl_quote=1.0,
            total_fees_quote=0.0,
            total_funding_quote=0.0,
            net_pnl_quote=1.0,
            return_pct_unlev=0.1,
        ),
    ]
    bundle = LedgerBundle("hl_f", "hyperliquid", "acc", str(tmp_path), "sha", positions=positions)

    bin_funding_called_syms: list[str] = []

    def _fake_hl_candles(raw_coin: str, tf: str, start_ms: int, end_ms: int) -> pd.DataFrame | None:
        if raw_coin == "BTCUSDT":
            return None  # triggers Binance klines fallback
        return _make_ohlcv_df(day0, 15, bar_ms=h_ms)

    def _fake_bin_klines(sym: str, tf: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame:
        return _make_ohlcv_df(day0, 15, bar_ms=h_ms)

    def _fake_hl_funding(raw_coin: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame | None:
        if raw_coin == "ETH":
            return pd.DataFrame(
                {
                    "funding_time_ms": [day0 + 2 * h_ms, day0 + 4 * h_ms, cutoff_ms],
                    "funding_rate": [0.0001, 0.0002, 0.0099],  # cutoff_ms MUST be dropped!
                }
            )
        return None  # BTCUSDT, xyz:EWY, @151 return None from HL funding

    def _fake_bin_funding(sym: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame | None:
        bin_funding_called_syms.append(sym)
        return pd.DataFrame(
            {
                "funding_time_ms": [day0, day0 + 8 * h_ms, cutoff_ms],
                "funding_rate": [0.0003, 0.0004, 0.0088],  # cutoff_ms MUST be dropped!
            }
        )

    monkeypatch.setattr(mkt_mod, "_fetch_hyperliquid_candles", _fake_hl_candles)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_klines_rest", _fake_bin_klines)
    monkeypatch.setattr(mkt_mod, "_fetch_hyperliquid_funding", _fake_hl_funding)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_funding_rest", _fake_bin_funding)

    out = tmp_path / "hl_mkt"
    mkt_mod.fetch_market_data_for_bundle(
        bundle,
        out,
        tf="1h",
        benchmark="BTCUSDT",
        include_funding=True,
        cutoff_utc=cutoff_ms,
        sleep_sec=0.0,
    )

    # Binance UM funding fallback MUST be called ONLY for BTCUSDT (NEVER for xyz:EWY or @151!)
    assert bin_funding_called_syms == ["BTCUSDT"]

    manifest = json.loads((out / "universe_manifest.json").read_text(encoding="utf-8"))
    msyms = manifest["symbols"]
    assert msyms["ETH"]["funding_source"] == "hyperliquid"
    assert msyms["BTCUSDT"]["funding_source"] == "binance_um_fallback"
    assert msyms["XYZ:EWY"]["funding_source"] is None
    assert msyms["@151"]["funding_source"] is None

    # Cutoff `< cutoff_ts_ms` enforced identically on both HL and Binance fallback funding!
    fr_eth = pd.read_csv(out / "funding" / "ETH_funding.csv.gz")
    assert (fr_eth["funding_time_ms"] < cutoff_ms).all()
    assert len(fr_eth) == 2

    fr_btc = pd.read_csv(out / "funding" / "BTCUSDT_funding.csv.gz")
    assert (fr_btc["funding_time_ms"] < cutoff_ms).all()
    assert len(fr_btc) == 2
    assert not (out / "funding" / "XYZ__EWY_funding.csv.gz").exists()
    assert not (out / "funding" / "@151_funding.csv.gz").exists()


# ---------------------------------------------------------------------------
# C-04: RFC-V051-XS-LEADER-DISPERSION (vol_adj_ret_30d + liquidity_leader modes)
# ---------------------------------------------------------------------------


def test_c04_vol_adj_ret_30d_and_liquidity_leader_causality_canary() -> None:
    day0 = 1_735_689_600_000
    d_ms = 86_400_000
    n = 90
    rng = np.random.default_rng(77)

    # 1. Invalid long_leg_mode raises ValueError
    mkt_tiny = {"AAAUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms)}
    for bad_mode in ("unknown_mode", "", "btc_hardcoded"):
        with pytest.raises(ValueError):
            run_cross_sectional_kernel(mkt_tiny, params={"long_leg_mode": bad_mode})

    # 2. `vol_adj_ret_30d` exact formula & shift(1) causality mutation canary
    from rea_quant.ingest.market_data import build_causal_universe_panel

    c_a = 100.0 * np.exp(np.cumsum(rng.normal(0.004, 0.01, size=n)))
    c_b = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.03, size=n)))
    mkt = {
        "AAAUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=c_a, quote_vol=50_000_000.0),
        "BBBUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=c_b, quote_vol=10_000_000.0),
    }
    panel = build_causal_universe_panel(mkt, min_history_bars=5, shift_bars=1)
    scores, rvol = compute_causal_xs_factor_panel(panel, factor_name="vol_adj_ret_30d")

    t_check = 55
    ts_check = int(panel.close.index[t_check])
    # Exact formula check on bar t_check
    c_lag = panel.close.astype(float).clip(lower=1e-9).shift(1)
    exp_val = (c_lag.iloc[t_check]["AAAUSDT"] / c_lag.iloc[t_check - 30]["AAAUSDT"] - 1.0) / rvol.iloc[t_check]["AAAUSDT"]
    assert float(scores.iloc[t_check]["AAAUSDT"]) == pytest.approx(float(exp_val), rel=1e-10)

    # Mutate close & quote_volume at bar >= t_check (keeping open[t_check] identical) -> scores <= t_check invariant!
    mkt_mut = {k: v.copy() for k, v in mkt.items()}
    mkt_mut["BBBUSDT"].loc[t_check:, "close"] *= 4.0
    mkt_mut["BBBUSDT"].loc[t_check:, "high"] *= 4.0
    mkt_mut["BBBUSDT"].loc[t_check:, "quote_volume"] = 9_999_999_999.0  # 200x spike starting AT t_check!
    panel_mut = build_causal_universe_panel(mkt_mut, min_history_bars=5, shift_bars=1)
    scores_mut, _ = compute_causal_xs_factor_panel(panel_mut, factor_name="vol_adj_ret_30d")
    pd.testing.assert_frame_equal(scores.loc[:ts_check], scores_mut.loc[:ts_check])

    # Kernel-level causality canary for `liquidity_leader`:
    # At bar t_check, BBBUSDT's volume spikes 200x, but `liquidity_leader` at t_check MUST still hold AAAUSDT!
    params_ll = {
        "factor": "vol_adj_ret_30d",
        "long_leg_mode": "liquidity_leader",
        "top_k_long": 1,
        "top_k_short": 0,
        "min_history_bars": 5,
        "rebalance_interval_hours": 24,
    }
    res_base = run_cross_sectional_kernel(mkt, params=params_ll, mode="long_only")
    res_mut = run_cross_sectional_kernel(mkt_mut, params=params_ll, mode="long_only")
    day_check = pd.to_datetime(ts_check, unit="ms", utc=True).strftime("%Y-%m-%d")
    day_next = pd.to_datetime(int(panel.close.index[t_check + 1]), unit="ms", utc=True).strftime("%Y-%m-%d")
    assert res_base["daily_holdings"][day_check]["longs"] == ["AAAUSDT"]
    assert res_mut["daily_holdings"][day_check]["longs"] == ["AAAUSDT"]  # Zero lookahead from bar t_check!
    # On bar t_check + 1 (strictly causal next bar!), BBBUSDT's lagged 30d volume overtakes AAAUSDT -> immediate switch (no hysteresis)!
    assert res_mut["daily_holdings"][day_next]["longs"] == ["BBBUSDT"]

    # Deterministic alphabetical tie-break when lagged 30d dollar volumes are identical
    mkt_tie = {
        "ZZZUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=c_a, quote_vol=20_000_000.0),
        "AAAUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=c_b, quote_vol=20_000_000.0),
    }
    res_tie = run_cross_sectional_kernel(mkt_tie, params=params_ll, mode="long_only")
    assert res_tie["daily_holdings"][day_check]["longs"] == ["AAAUSDT"]


def test_c04_liquidity_leader_excludes_delisted_zombie_symbols() -> None:
    day0 = 1_735_689_600_000
    d_ms = 86_400_000
    n = 90

    # ZOMBIEUSDT had 100x higher volume on days 0..24, then delisted (no bars after day 24)!
    df_zombie = _make_ohlcv_df(day0, 25, bar_ms=d_ms, closes=np.full(25, 100.0), quote_vol=5_000_000_000.0)
    # ACTIVE_A trades all 90 days with 50M/day; ACTIVE_B trades all 90 days with 10M/day
    df_act_a = _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 + np.arange(n) * 0.2, quote_vol=50_000_000.0)
    df_act_b = _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 - np.arange(n) * 0.1, quote_vol=10_000_000.0)

    res = run_cross_sectional_kernel(
        {"ZOMBIEUSDT": df_zombie, "ACTIVEAUSDT": df_act_a, "ACTIVEBUSDT": df_act_b},
        params={
            "factor": "vol_adj_ret_30d",
            "long_leg_mode": "liquidity_leader",
            "top_k_long": 1,
            "top_k_short": 1,
            "min_history_bars": 5,
        },
        mode="long_short_neutral",
    )
    # On day 60 (35 days after ZOMBIEUSDT delisted), ZOMBIEUSDT MUST NEVER be held!
    day60 = pd.to_datetime(day0 + 60 * d_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
    assert res["daily_holdings"][day60]["longs"] == ["ACTIVEAUSDT"]
    assert "ZOMBIEUSDT" not in res["daily_holdings"][day60]["longs"]
    assert "ZOMBIEUSDT" not in res["daily_holdings"][day60]["shorts"]


def test_c04_disjoint_short_pool_always_excludes_long_sel() -> None:
    day0 = 1_735_689_600_000
    d_ms = 86_400_000
    n = 90
    idx = np.arange(n, dtype=float)

    # LEADERUSDT has highest volume (100M/day) AND steepest downtrend (worst vol_adj_ret_30d & bearish < EMA50!)
    # ALT1..ALT4 have lower volume (5M..20M/day) and milder trends
    mkt = {
        "LEADERUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=200.0 * np.exp(-0.008 * idx), quote_vol=100_000_000.0),
        "ALT1USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 * np.exp(-0.004 * idx), quote_vol=20_000_000.0),
        "ALT2USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 * np.exp(-0.002 * idx), quote_vol=15_000_000.0),
        "ALT3USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 * np.exp(0.002 * idx), quote_vol=10_000_000.0),
        "ALT4USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 * np.exp(0.005 * idx), quote_vol=5_000_000.0),
    }

    day70 = pd.to_datetime(day0 + 70 * d_ms, unit="ms", utc=True).strftime("%Y-%m-%d")

    # Mode 1: `liquidity_leader` -> LEADERUSDT is LONG, never in shorts!
    r_ll = run_cross_sectional_kernel(
        mkt,
        params={
            "factor": "vol_adj_ret_30d",
            "long_leg_mode": "liquidity_leader",
            "top_k_long": 1,
            "top_k_short": 2,
            "min_history_bars": 5,
            "gross_long_target": 0.5,
            "gross_short_target": 0.5,
        },
        mode="long_short_neutral",
    )
    assert r_ll["daily_holdings"][day70]["longs"] == ["LEADERUSDT"]
    assert "LEADERUSDT" not in r_ll["daily_holdings"][day70]["shorts"]
    assert set(r_ll["daily_holdings"][day70]["shorts"]) == {"ALT1USDT", "ALT2USDT"}

    # Mode 2: `liquidity_leader_trend_gated` (LEADERUSDT is bearish!) ->
    # LEADERUSDT flips to -0.5 * w (short), AND STILL excluded from short_pool so ALT1 & ALT2 are ALSO shorted!
    r_tg = run_cross_sectional_kernel(
        mkt,
        params={
            "factor": "vol_adj_ret_30d",
            "long_leg_mode": "liquidity_leader_trend_gated",
            "top_k_long": 1,
            "top_k_short": 2,
            "min_history_bars": 5,
            "gross_long_target": 0.5,
            "gross_short_target": 0.5,
        },
        mode="long_short_neutral",
    )
    assert r_tg["daily_holdings"][day70]["longs"] == []
    # 3 distinct shorts: LEADERUSDT (at -0.5 * 0.5 = -0.25) + ALT1USDT (-0.25) + ALT2USDT (-0.25) = total 0.75x short notional!
    assert set(r_tg["daily_holdings"][day70]["shorts"]) == {"LEADERUSDT", "ALT1USDT", "ALT2USDT"}
    b70 = next(r for r in r_tg["bar_accounting"] if r["ts_ms"] == day0 + 70 * d_ms)
    assert b70["long_notional"] == pytest.approx(0.0, abs=1e-6)
    # Total short notional ~ 0.75 * mtm_equity (NOT 1.0 * mtm_equity which would happen if LEADERUSDT double-entered short_pool!)
    ratio_short = b70["short_notional"] / max(b70["mtm_equity"], 1e-9)
    assert 0.65 <= ratio_short <= 0.85


def test_c04_liquidity_leader_trend_gated_anti_splicing_long_only_and_flip_qty_exact(tmp_path: Path) -> None:
    day0 = 1_735_689_600_000
    d_ms = 86_400_000
    n = 110
    idx = np.arange(n, dtype=float)

    # 1. Anti-splicing test (`VETO-03`):
    #    HIGHPX ($50,000, downtrending) leads volume days 0..49; LOWPX ($10, strong uptrend) leads volume days 50..109!
    #    If prices were spliced before EMA50, switching $50,000 -> $10 would falsely trigger bearish!
    #    With per-symbol lagged EMA50 computed BEFORE leader indexing, LOWPX MUST be BULLISH (+w LONG)!
    qv_high = np.where(idx < 45, 500_000_000.0, 1_000_000.0)
    qv_low = np.where(idx < 45, 10_000_000.0, 900_000_000.0)
    mkt_splice = {
        "HIGHPXUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=50_000.0 * np.exp(-0.004 * idx), quote_vol=qv_high),
        "LOWPXUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=10.0 * np.exp(0.006 * idx), quote_vol=qv_low),
        "ALT1USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=50.0 * np.exp(-0.005 * idx), quote_vol=5_000_000.0),
    }
    r_splice = run_cross_sectional_kernel(
        mkt_splice,
        params={
            "factor": "vol_adj_ret_30d",
            "long_leg_mode": "liquidity_leader_trend_gated",
            "top_k_long": 1,
            "top_k_short": 1,
            "min_history_bars": 5,
        },
        mode="long_only",
    )
    # Day 80: LOWPXUSDT is leader by lagged 30d volume AND above its own EMA50 -> MUST be LONG (not falsely spliced bearish)!
    day80 = pd.to_datetime(day0 + 80 * d_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
    assert r_splice["daily_holdings"][day80]["longs"] == ["LOWPXUSDT"]
    assert r_splice["daily_holdings"][day80]["shorts"] == []

    # 2. `long_only` guard & `long_short_neutral` flip with VETO #10 qty-exact accounting:
    #    Leader rises cleanly days 0..49 (bullish > EMA50), then crashes days 50..109 (bearish < EMA50).
    c_flip = np.concatenate([100.0 * np.exp(0.008 * np.arange(50)), 100.0 * np.exp(0.008 * 49) * np.exp(-0.015 * np.arange(1, 61))])
    mkt_flip = {
        "LEADUSDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=c_flip, quote_vol=200_000_000.0),
        "ALT1USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 * np.exp(-0.002 * idx), quote_vol=10_000_000.0),
        "ALT2USDT": _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=100.0 * np.exp(0.001 * idx), quote_vol=10_000_000.0),
    }

    # In `long_only`: bearish leader MUST go to 0.0 (CASH), NEVER short!
    r_lo = run_cross_sectional_kernel(
        mkt_flip,
        params={
            "factor": "vol_adj_ret_30d",
            "long_leg_mode": "liquidity_leader_trend_gated",
            "top_k_long": 1,
            "top_k_short": 0,
            "min_history_bars": 5,
        },
        mode="long_only",
    )
    assert all(t["direction"] == "LONG" for t in r_lo["sim_trades"])
    assert all(r["short_notional"] == 0.0 for r in r_lo["bar_accounting"])
    day45 = pd.to_datetime(day0 + 45 * d_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
    day95 = pd.to_datetime(day0 + 95 * d_ms, unit="ms", utc=True).strftime("%Y-%m-%d")
    assert r_lo["daily_holdings"][day45]["longs"] == ["LEADUSDT"]
    assert r_lo["daily_holdings"][day95]["longs"] == []  # Went to CASH!

    # In `long_short_neutral`: bearish leader flips from LONG (+w) to SHORT (-0.5 * w) with qty-exact `rebalance_flip`!
    r_ls = run_cross_sectional_kernel(
        mkt_flip,
        params={
            "factor": "vol_adj_ret_30d",
            "long_leg_mode": "liquidity_leader_trend_gated",
            "top_k_long": 1,
            "top_k_short": 1,
            "min_history_bars": 5,
            "gross_long_target": 0.5,
            "gross_short_target": 0.5,
        },
        mode="long_short_neutral",
    )
    assert r_ls["daily_holdings"][day45]["longs"] == ["LEADUSDT"]
    assert "LEADUSDT" in r_ls["daily_holdings"][day95]["shorts"]
    lead_flips = [t for t in r_ls["sim_trades"] if t["symbol"] == "LEADUSDT" and t["exit_reason"] == "rebalance_flip"]
    assert len(lead_flips) >= 1

    # 3. End-to-end `replicate.py` pass-through of `long_leg_mode` and `vol_adj_ret_30d` from strategy_spec.json
    mkt_dir = tmp_path / "xs_mkt"
    mkt_dir.mkdir()
    for sym, df in mkt_flip.items():
        df.to_csv(mkt_dir / f"{sym}.csv.gz", index=False, compression="gzip")
    spec_path = tmp_path / "strategy_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "archetype": "cross_sectional_stat_arb",
                "kernel_params": {
                    "cross_sectional_rotational": {
                        "factor": "vol_adj_ret_30d",
                        "long_leg_mode": "liquidity_leader_trend_gated",
                        "top_k_long": 1,
                        "top_k_short": 1,
                        "min_history_bars": 5,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    rep_res = run_replication(
        spec_path,
        mkt_dir,
        out_dir=tmp_path / "xs_rep_out",
        kernel="cross_sectional_rotational",
        mode="long_short_neutral",
        eval_tag="DEV",
    )
    assert rep_res["report"]["kernel"] == "cross_sectional_rotational"
    assert rep_res["report"]["headline"]["trades_count"] >= 2


def test_c04_factor_rank_bit_for_bit_backward_compat_and_c05_version() -> None:
    day0 = 1_735_689_600_000
    d_ms = 86_400_000
    n = 80
    rng = np.random.default_rng(101)
    mkt = {
        f"SYM{k}USDT": _make_ohlcv_df(
            day0,
            n,
            bar_ms=d_ms,
            closes=100.0 * np.exp(np.cumsum(rng.normal(0.001 * (k - 2), 0.02, size=n))),
            quote_vol=float((k + 1) * 10_000_000),
        )
        for k in range(6)
    }
    base_p = {"factor": "vol_adj_skip14_2", "top_k_long": 2, "top_k_short": 2, "min_history_bars": 5}
    r_default = run_cross_sectional_kernel(mkt, params=base_p, mode="long_short_neutral")
    r_explicit = run_cross_sectional_kernel(mkt, params={**base_p, "long_leg_mode": "factor_rank"}, mode="long_short_neutral")
    assert r_default["sim_trades"] == r_explicit["sim_trades"]
    assert r_default["headline"] == r_explicit["headline"]
    assert r_default["bar_accounting"] == r_explicit["bar_accounting"]
    assert r_default["daily_holdings"] == r_explicit["daily_holdings"]
    assert r_default["daily_mtm_df"].equals(r_explicit["daily_mtm_df"])

    # C-05: manifest version parity (>= 0.5.1) & SKILL.md < 8,192 B
    repo_root = Path(__file__).resolve().parent.parent
    ver = rea_quant.__version__
    assert tuple(int(x) for x in ver.split(".")[:3]) >= (0, 5, 1)
    assert f'version = "{ver}"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    skill_bytes = (repo_root / "skills" / "rea-quant" / "SKILL.md").read_bytes()
    assert len(skill_bytes) < 8192, f"SKILL.md exceeded 8192 bytes: {len(skill_bytes)}"
    assert f'version: "{ver}"' in skill_bytes.decode("utf-8")
    for rel in (
        ".claude-plugin/plugin.json",
        ".cursor-plugin/plugin.json",
        ".codex-plugin/plugin.json",
    ):
        assert json.loads((repo_root / rel).read_text(encoding="utf-8"))["version"] == ver
