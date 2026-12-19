"""Comprehensive v0.2.0 unit & regression tests covering all gatekeeper-approved P0/P1 upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from rea_quant.forensics import (
    compute_markout_and_copy_decay,
    extract_windowed_daily_twr,
    run_edge_decomposition_and_kill_switches,
    run_execution_forensics,
    score_botness_and_archetype,
)
from rea_quant.ingest import (
    load_binance_copy_dir,
    load_hyperliquid_dir,
    load_local_market_dir,
    load_polymarket_dir,
    lookup_market_df,
)
from rea_quant.ingest.binance_copy import _http_post_json_retry
from rea_quant.ingest.polymarket import fetch_polymarket_wallet
from rea_quant.ingest.reconstruct import (
    aggregate_fills_to_logical_orders,
    classify_entry_mode,
    reconcile_orders_to_positions,
    reconstruct_equity_rollback,
    reconstruct_round_trips_from_fills,
)
from rea_quant.pipeline import dissect_bundle
from rea_quant.protocol import generate_review_tasks, validate_strategy_package
from rea_quant.reverse.entry_tournament import _run_passive_ladder_anchor_tournament
from rea_quant.reverse.exit_tournament import run_exit_and_risk_reverse, synthesize_faithful_vs_hardened_spec
from rea_quant.reverse.observability import _evaluate_direction_observability, run_observability_ceiling
from rea_quant.schema import (
    CashflowEvent,
    CanonicalFill,
    CanonicalPosition,
    EquityPoint,
    LedgerBundle,
    make_canonical_id,
)


def _make_ohlcv(start_ms: int, n: int, step_ms: int, base_px: float = 100.0, drift: float = 0.0, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.002, size=n)
    c = base_px * np.exp(np.cumsum(rets))
    o = np.roll(c, 1)
    o[0] = base_px
    h = np.maximum(o, c) * 1.003
    l = np.minimum(o, c) * 0.997
    return pd.DataFrame(
        {
            "ts_ms": start_ms + np.arange(n, dtype=np.int64) * step_ms,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": np.full(n, 1000.0),
        }
    )


def test_market_dir_loading_not_dropped_as_mark_metausdt_hip3_and_btc_fallback(tmp_path: Path):
    mkt = tmp_path / "market"
    mkt.mkdir()
    df_btc = _make_ohlcv(1_700_000_000_000, 100, 60_000, 50000.0, seed=1)
    df_meta = _make_ohlcv(1_700_000_000_000, 100, 60_000, 600.0, seed=2)
    df_hip3 = _make_ohlcv(1_700_000_000_000, 100, 60_000, 80.0, seed=3)

    # Files placed directly inside `market/` MUST NOT match `"mark" in "market"`!
    df_btc.to_csv(mkt / "BTCUSDT.csv.gz", index=False, compression="gzip")
    df_meta.to_csv(mkt / "METAUSDT.csv.gz", index=False, compression="gzip")
    df_hip3.to_csv(mkt / "XYZ__EWY.csv.gz", index=False, compression="gzip")

    # Separate mark_price_1m subdir attaches mark_high/mark_low/mark_close
    mark_dir = mkt / "mark_price_1m"
    mark_dir.mkdir()
    df_mark = df_btc.copy()
    df_mark["high"] = df_mark["close"] * 1.001
    df_mark["low"] = df_mark["close"] * 0.999
    df_mark.to_csv(mark_dir / "BTCUSDT.csv.gz", index=False, compression="gzip")

    ohlcv, bars_1s = load_local_market_dir(mkt)
    assert "BTCUSDT" in ohlcv
    assert "METAUSDT" in ohlcv
    assert "XYZ:EWY" in ohlcv
    assert "mark_close" in ohlcv["BTCUSDT"].columns
    assert "mark_high" in ohlcv["BTCUSDT"].columns
    assert "mark_low" in ohlcv["BTCUSDT"].columns
    assert lookup_market_df(ohlcv, "XYZ:EWY", "xyz:EWY") is not None
    assert lookup_market_df(ohlcv, "XYZ__EWY") is not None
    assert len(bars_1s) == 0

    # Directory containing only `btc_1m.csv` should populate BTCUSDT gracefully
    mkt2 = tmp_path / "only_btc_1m"
    mkt2.mkdir()
    df_btc.to_csv(mkt2 / "btc_1m.csv", index=False)
    ohlcv2, _ = load_local_market_dir(mkt2)
    assert "BTCUSDT" in ohlcv2


def test_market_data_polymarket_v2_probability_curve_and_markout_pp(tmp_path: Path):
    mkt = tmp_path / "market"
    mkt.mkdir()
    tid = "10787282039819033418548831858998190665254763701498322436075546554800282475005"
    start_s = 1_796_000_000
    pts = [{"timestamp": start_s + i * 60, "price": round(0.45 + 0.002 * min(i, 20), 4), "resolution_seconds": 60} for i in range(60)]
    (mkt / f"{tid}.json").write_text(
        json.dumps({"token_id": tid, "canonical_symbol": "test-game:TeamA", "data": pts}),
        encoding="utf-8",
    )
    ohlcv, _ = load_local_market_dir(mkt)
    df = lookup_market_df(ohlcv, "test-game:TeamA", raw_symbol=tid)
    assert df is not None
    assert len(df) == 60
    assert df.attrs.get("series_type") == "probability_curve"
    assert abs(float(df["close"].iloc[0]) - 0.45) < 1e-6

    pos = CanonicalPosition(
        round_trip_id="rt1",
        venue="polymarket",
        account_id="0x1",
        asset_class="prediction",
        canonical_symbol="test-game:TeamA",
        raw_symbol=tid,
        direction="LONG",
        status="CLOSED",
        open_ts_ms=(start_s + 60) * 1000,
        close_ts_ms=(start_s + 3000) * 1000,
        hold_duration_sec=2940.0,
        entry_order_count=1,
        exit_order_count=1,
        raw_fill_count=2,
        max_qty=100.0,
        total_entry_qty=100.0,
        total_exit_qty=100.0,
        avg_entry_price=0.45,
        initial_entry_price=0.45,
        avg_exit_price=1.0,
        peak_notional_usd=45.0,
        gross_pnl_quote=55.0,
        net_pnl_quote=55.0,
        return_pct_unlev=55.0 / 45.0,
    )
    bundle = LedgerBundle("pm", "polymarket", "0x1", str(tmp_path), "sha", positions=[pos], market_ohlcv=ohlcv)
    mk = compute_markout_and_copy_decay(bundle)
    assert len(mk["markout_table"]) >= 2
    assert mk["markout_table"][0]["all_median_pp"] > 0.0


def test_reconstruct_falsy_zero_exit_price():
    fills = [
        CanonicalFill(
            canonical_fill_id=make_canonical_id("fz", 1),
            venue="polymarket",
            account_id="0x1",
            asset_class="prediction",
            raw_symbol="tok1",
            canonical_symbol="mkt:Yes",
            event_type="TRADE",
            side="BUY",
            timestamp_ms=1_700_000_000_000,
            qty=100.0,
            price=0.40,
            notional_quote=40.0,
            fee_quote=0.5,
            seq_tiebreaker=1,
        ),
        CanonicalFill(
            canonical_fill_id=make_canonical_id("fz", 2),
            venue="polymarket",
            account_id="0x1",
            asset_class="prediction",
            raw_symbol="tok1",
            canonical_symbol="mkt:Yes",
            event_type="REDEEM",
            side="SELL",
            timestamp_ms=1_700_003_600_000,
            qty=100.0,
            price=0.0,
            notional_quote=0.0,
            fee_quote=0.0,
            seq_tiebreaker=2,
        ),
    ]
    _, positions = reconstruct_round_trips_from_fills(fills, allow_short=False)
    assert len(positions) == 1
    p = positions[0]
    assert p.avg_exit_price == 0.0
    assert abs(p.gross_pnl_quote - (-40.0)) < 1e-6
    assert abs(p.net_pnl_quote - (-40.5)) < 1e-6
    assert p.status == "EXPIRED_WORTHLESS"


def test_one_way_mode_both_reconciles_exits_and_multi_wave_passive_ladder():
    t0 = 1_790_000_000_000
    pos = CanonicalPosition(
        round_trip_id="rt_ow",
        venue="binance_copy",
        account_id="acc1",
        asset_class="crypto_perp",
        canonical_symbol="TESTUSDT",
        raw_symbol="TESTUSDT",
        direction="SHORT",
        status="CLOSED",
        open_ts_ms=t0,
        close_ts_ms=t0 + 60_000,
        hold_duration_sec=60.0,
        entry_order_count=0,
        exit_order_count=0,
        raw_fill_count=0,
        max_qty=50.0,
        total_entry_qty=50.0,
        total_exit_qty=50.0,
        avg_entry_price=1.02,
        avg_exit_price=0.98,
        peak_notional_usd=51.0,
        gross_pnl_quote=2.0,
        net_pnl_quote=2.0,
        return_pct_unlev=0.0392,
    )
    # 5 resting LIMIT entry rungs (wave 1 at t0-120s, wave 2 at t0+5s) + 5 equal MARKET TWAP exit clips (positionSide="BOTH")
    orders: list[CanonicalFill] = []
    for i in range(5):
        px = round(1.00 + 0.01 * i, 4)
        ord_ms = t0 - 120_000 if i < 3 else t0 + 5_000
        fill_ms = t0 + i * 200 if i < 3 else t0 + 15_000 + i * 200
        orders.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id("ow_e", i),
                venue="binance_copy",
                account_id="acc1",
                asset_class="crypto_perp",
                raw_symbol="TESTUSDT",
                canonical_symbol="TESTUSDT",
                event_type="TRADE",
                side="SELL",
                order_type="LIMIT",
                position_side="BOTH",
                order_time_ms=ord_ms,
                timestamp_ms=fill_ms,
                qty=10.0,
                price=px,
                notional_quote=10.0 * px,
                liquidity_role="MAKER",
                seq_tiebreaker=i,
            )
        )
    for j in range(5):
        c_ms = t0 + 50_000 + j * 2500
        orders.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id("ow_x", j),
                venue="binance_copy",
                account_id="acc1",
                asset_class="crypto_perp",
                raw_symbol="TESTUSDT",
                canonical_symbol="TESTUSDT",
                event_type="TRADE",
                side="BUY",
                order_type="MARKET",
                position_side="BOTH",
                order_time_ms=c_ms - 20,
                timestamp_ms=c_ms,
                qty=10.0,
                price=0.98,
                notional_quote=9.8,
                venue_realized_pnl=0.4,
                liquidity_role="TAKER",
                seq_tiebreaker=10 + j,
            )
        )

    rec = reconcile_orders_to_positions([pos], orders)
    assert rec["linked_orders"] == 10
    assert rec["unmatched_orders"] == 0
    assert rec["fully_reconciled_positions"] == 1
    assert pos.entry_order_count == 5  # Distinct prices in same second NOT collapsed!
    assert pos.exit_order_count == 5
    assert pos.entry_mode == "PASSIVE_LIMIT_SCALED"


def test_binance_copy_partially_closed_bnb_transfer_and_rate_limit_retry(tmp_path: Path):
    bdir = tmp_path / "bcopy"
    bdir.mkdir()
    t0 = 1_790_000_000_000
    (bdir / "detail.json").write_text(
        json.dumps(
            {
                "data": {
                    "leadPortfolioId": "999",
                    "nickname": "test_bot",
                    "marginBalance": "10000.0",
                    "positionShow": False,
                    "tag": ["API_KEY_TRADE"],
                    "tagItemVos": [{"tagName": "Tradfi"}],
                }
            }
        ),
        encoding="utf-8",
    )
    (bdir / "performance.json").write_text(
        json.dumps({"90D": {"code": "000000", "data": {"roi": 12.5, "mdd": 4.2, "sharpRatio": "2.1"}}}),
        encoding="utf-8",
    )
    (bdir / "positions.json").write_text(
        json.dumps(
            [
                {
                    "positionId": "p1",
                    "symbol": "BTCUSDT",
                    "side": "Long",
                    "opened": t0,
                    "closed": t0 + 3_600_000,
                    "avgCost": 50000.0,
                    "avgClosePrice": 51000.0,
                    "closingPnl": 100.0,
                    "maxOpenInterest": 0.1,
                    "closedVolume": 0.1,
                    "status": "Closed",
                },
                {
                    "positionId": "p2",
                    "symbol": "ETHUSDT",
                    "side": "Long",
                    "opened": t0 + 7_200_000,
                    "closed": None,
                    "avgCost": 3000.0,
                    "avgClosePrice": 2950.0,
                    "closingPnl": -50.0,
                    "maxOpenInterest": 1.0,
                    "closedVolume": 1.0,
                    "status": "Partially Closed",
                },
            ]
        ),
        encoding="utf-8",
    )
    (bdir / "transfers.json").write_text(
        json.dumps(
            [
                {"time": t0 + 1_000_000, "coin": "BNB", "amount": 0.5, "transType": "LEAD_FEE_DEPOSIT"},
                {"time": t0 + 2_000_000, "coin": "USDT", "amount": 500.0, "transType": "DEPOSIT"},
            ]
        ),
        encoding="utf-8",
    )
    bundle = load_binance_copy_dir(bdir)
    assert bundle.positions[1].status == "PARTIALLY_CLOSED"
    assert bundle.metadata["platform_summary"]["apiKeyTag"] is True
    assert bundle.metadata["platform_summary"]["tradFiTag"] is True
    assert bundle.metadata["platform_summary"]["positionShow"] is False
    # BNB fee deposit must be tagged FEE_DEPOSIT and excluded from USD equity rollback!
    bnb_cf = [c for c in bundle.cashflows if c.quote_currency == "BNB"]
    assert len(bnb_cf) == 1 and bnb_cf[0].event_type == "FEE_DEPOSIT"
    f = run_execution_forensics(bundle)
    assert f["headline"]["partially_closed_pnl_usd"] == -50.0
    assert abs(f["headline"]["all_in_net_pnl_usd"] - 50.0) < 1e-6

    # Rate-limit retry helper retries `11012005` cleanly
    calls = {"n": 0}

    def fake_post(url, body, timeout=20):
        calls["n"] += 1
        if calls["n"] < 3:
            return {"code": "11012005", "message": "busy", "data": None, "success": False}
        return {"code": "000000", "data": {"list": [{"id": 1}], "total": 1}, "success": True}

    with patch("rea_quant.ingest.binance_copy._http_post_json", side_effect=fake_post), patch("time.sleep"):
        res = _http_post_json_retry("https://example.com", {})
        assert res["code"] == "000000"
        assert calls["n"] == 3


def test_hyperliquid_start_position_chaining_spot_fee_daily_funding_and_unified_equity(tmp_path: Path):
    hdir = tmp_path / "hl_v2"
    hdir.mkdir()
    day0 = 1_795_219_200_000  # 2026-11-21 00:00:00 UTC
    t_open = day0 + 4 * 3_600_000 + 30 * 60_000
    t_close = day0 + 7 * 3_600_000

    # Same-ms scrambled tid fills (tid order != startPosition order!) + spot @151 base-asset UETH fee + truncated book
    fills = [
        # Same-ms ETH fills with scrambled tids (tid 999 happens BEFORE tid 100!)
        {"coin": "ETH", "px": "3000.0", "sz": "2.0", "side": "B", "time": t_open, "startPosition": "0.0", "closedPnl": "0.0", "oid": 1, "crossed": True, "fee": "2.0", "feeToken": "USDC", "tid": 999},
        {"coin": "ETH", "px": "3000.0", "sz": "3.0", "side": "B", "time": t_open, "startPosition": "2.0", "closedPnl": "0.0", "oid": 1, "crossed": True, "fee": "3.0", "feeToken": "USDC", "tid": 100},
        {"coin": "ETH", "px": "3100.0", "sz": "5.0", "side": "A", "time": t_close, "startPosition": "5.0", "closedPnl": "500.0", "oid": 2, "crossed": False, "fee": "1.0", "feeToken": "USDC", "tid": 200},
        # Spot @151: buy 10 @ 2000 with fee=0.01 UETH -> credited qty 9.99; sell 9.99 @ 2100 with fee=3.0 USDC
        {"coin": "@151", "px": "2000.0", "sz": "10.0", "side": "B", "time": t_open + 1000, "startPosition": "0.0", "closedPnl": "0.0", "oid": 3, "crossed": True, "fee": "0.01", "feeToken": "UETH", "tid": 300},
        {"coin": "@151", "px": "2100.0", "sz": "9.99", "side": "A", "time": t_close + 1000, "startPosition": "9.99", "closedPnl": "0.0", "oid": 4, "crossed": False, "fee": "3.0", "feeToken": "USDC", "tid": 400},
        # Truncated HIP-3 book starting mid-position at startPosition=+100 followed by Close Long SELL 100
        {"coin": "xyz:EWY", "px": "105.0", "sz": "100.0", "side": "A", "time": t_close + 2000, "startPosition": "100.0", "closedPnl": "420.0", "oid": 5, "crossed": False, "fee": "2.0", "feeToken": "USDC", "tid": 500},
    ]
    (hdir / "hl_fills.json").write_text(json.dumps(fills), encoding="utf-8")
    # Daily-aggregated funding at 00:00 UTC with nSamples=3 (must attribute 100% to ETH position opened at 04:30 UTC!)
    (hdir / "hl_funding.json").write_text(
        json.dumps([{"time": day0, "delta": {"type": "funding", "coin": "ETH", "usdc": "-9.54", "szi": "5.0", "fundingRate": "0.0001", "nSamples": 3}}]),
        encoding="utf-8",
    )
    # Unified account: perp accountValue = "0.0", spot USDC = "350000"
    (hdir / "hl_state.json").write_text(json.dumps({"marginSummary": {"accountValue": "0.0"}}), encoding="utf-8")
    (hdir / "hl_spot_state.json").write_text(json.dumps({"balances": [{"coin": "USDC", "total": "350000.0"}]}), encoding="utf-8")

    bundle = load_hyperliquid_dir(hdir)
    rec = bundle.metadata["reconcile_summary"]
    assert rec["start_position_discontinuities"] == 0
    assert rec["mid_position_truncated_books"] == 1

    by_sym = {p.canonical_symbol: p for p in bundle.positions}
    # ETH daily funding attributed 100%
    assert abs(by_sym["ETHUSDT"].total_funding_quote - (-9.54)) < 1e-6
    # Spot @151 fee valued in USD (0.01 * 2000 + 3.0 = 23.0) & closes cleanly!
    spot_p = by_sym["@151"]
    assert spot_p.status == "CLOSED"
    assert abs(spot_p.total_fees_quote - 23.0) < 1e-6
    assert abs(spot_p.net_pnl_quote - 976.0) < 1e-6
    # Truncated HIP-3 book stays LONG (no phantom SHORT!), preserves raw_symbol casing & hip3_perp asset_class
    hip_p = by_sym["XYZ:EWY"]
    assert hip_p.direction == "LONG"
    assert hip_p.raw_symbol == "xyz:EWY"
    assert hip_p.asset_class == "hip3_perp"
    assert "mid_position_truncated_open" in hip_p.flags
    assert abs(hip_p.gross_pnl_quote - 420.0) < 1e-6
    # Unified equity not clamped to $100
    assert all((p.equity_at_open or 0) >= 300_000.0 for p in bundle.positions)


def test_polymarket_rebates_split_merge_long_only_and_unredeemed_loser(tmp_path: Path):
    pdir = tmp_path / "poly_v2"
    pdir.mkdir()
    t0 = 1_796_000_000
    activity = [
        # Protocol cashflows -> MUST route to CashflowEvent, NEVER `:999` BUY fills!
        {"type": "MAKER_REBATE", "timestamp": t0, "side": "", "price": 0.0, "size": 50.0, "usdc_size": 50.0, "token_id": "", "condition_id": "", "outcome_index": 999},
        {"type": "TAKER_REBATE", "timestamp": t0 + 10, "side": "", "price": 0.0, "size": 500.0, "usdc_size": 500.0, "token_id": "", "condition_id": "", "outcome_index": 999},
        {"type": "YIELD", "timestamp": t0 + 20, "side": "", "price": 0.0, "size": 25.0, "usdc_size": 25.0, "token_id": "", "condition_id": "", "outcome_index": 999},
        {"type": "REWARD", "timestamp": t0 + 30, "side": "", "price": 0.0, "size": 5.0, "usdc_size": 5.0, "token_id": "", "condition_id": "", "outcome_index": 999},
        # Pure delta-neutral treasury SPLIT + MERGE (0% fee, $0 loss!)
        {"type": "SPLIT", "timestamp": t0 + 100, "side": "", "price": 0.5, "size": 10000.0, "usdc_size": 10000.0, "token_id": "", "condition_id": "0xtreasury", "outcome_index": 999, "slug": "treasury-mkt"},
        {"type": "MERGE", "timestamp": t0 + 200, "side": "", "price": 0.0, "size": 10000.0, "usdc_size": 10000.0, "token_id": "", "condition_id": "0xtreasury", "outcome_index": 999, "slug": "treasury-mkt"},
        # Carry-in redeem exceeding in-window buy (100 bought, 500 redeemed -> clamp, NO phantom SHORT!)
        {"type": "TRADE", "timestamp": t0 + 300, "side": "BUY", "price": 0.50, "size": 100.0, "usdc_size": 50.5, "token_id": "tok_carry", "condition_id": "0xcarry", "outcome_index": 0, "outcome": "Yes", "slug": "carry-mkt", "event_slug": "evt-1"},
        {"type": "REDEEM", "timestamp": t0 + 900, "side": "", "price": 0.0, "size": 500.0, "usdc_size": 500.0, "token_id": "tok_carry", "condition_id": "0xcarry", "outcome_index": 0, "outcome": "Yes", "slug": "carry-mkt", "event_slug": "evt-1"},
        # Unredeemed expired loser (BUY 100 @ 0.45, no REDEEM; settled via poly_positions.json)
        {"type": "TRADE", "timestamp": t0 + 400, "side": "BUY", "price": 0.45, "size": 100.0, "usdc_size": 45.0, "token_id": "tok_lose", "condition_id": "0xlose", "outcome_index": 1, "outcome": "No", "slug": "lose-mkt", "event_slug": "evt-2"},
    ]
    positions_v2 = [
        {"token_id": "tok_lose", "condition_id": "0xlose", "status": "REDEEMABLE", "redeemable": True, "current_price": 0.0, "total_size": 100.0, "avg_price": 0.45, "total_pnl": -45.0, "last_event_at": t0 + 4000},
    ]
    (pdir / "poly_activity.json").write_text(json.dumps(activity), encoding="utf-8")
    (pdir / "poly_positions.json").write_text(json.dumps(positions_v2), encoding="utf-8")

    bundle = load_polymarket_dir(pdir)
    assert len(bundle.cashflows) == 4
    assert abs(sum(c.amount_quote for c in bundle.cashflows) - 580.0) < 1e-6
    assert all(":999" not in p.canonical_symbol for p in bundle.positions)
    assert all(p.direction == "LONG" for p in bundle.positions)  # Zero phantom SHORTs!

    by_tok = {p.raw_symbol: p for p in bundle.positions}
    assert "truncated_start_carry_in" in by_tok["tok_carry"].flags
    lose_p = by_tok["tok_lose"]
    assert lose_p.status == "EXPIRED_WORTHLESS"
    assert abs(lose_p.gross_pnl_quote - (-45.0)) < 1e-6

    f = run_execution_forensics(bundle)
    assert abs(f["headline"]["rebates_and_yield_usd"] - 580.0) < 1e-6

    # Verify fetch_polymarket_wallet passes `sort_by=TIMESTAMP` on status=CLOSED
    seen_urls: list[str] = []

    def fake_get(url, timeout=20):
        seen_urls.append(url)
        return {"data": [], "pagination": {"has_more": False}}

    with patch("rea_quant.ingest.polymarket._get_json", side_effect=fake_get), patch("time.sleep"):
        fetch_polymarket_wallet("0xabc", tmp_path / "pf_fetch")
    closed_urls = [u for u in seen_urls if "status=CLOSED" in u]
    assert closed_urls and all("sort_by=TIMESTAMP" in u for u in closed_urls)


def test_dynamic_bar_sec_1h_causal_copy_decay_and_matched_denominator():
    t0 = 1_790_000_000_000
    df_1h = _make_ohlcv(t0, 200, 3_600_000, base_px=100.0, drift=0.001, seed=7)
    # Create 4 closed positions: 2 on BTCUSDT (has 1h OHLCV), 2 on MISSINGUSDT (no OHLCV)
    positions = []
    for i, sym in enumerate(("BTCUSDT", "BTCUSDT", "MISSINGUSDT", "MISSINGUSDT")):
        i_open = 20 + i * 20
        i_close = i_open + 3  # 3h hold
        ep = float(df_1h["open"].iloc[i_open])
        xp = float(df_1h["open"].iloc[i_close])
        positions.append(
            CanonicalPosition(
                round_trip_id=f"p{i}",
                venue="test",
                account_id="acc",
                asset_class="crypto_perp",
                canonical_symbol=sym,
                direction="LONG",
                status="CLOSED",
                open_ts_ms=int(df_1h["ts_ms"].iloc[i_open]),
                close_ts_ms=int(df_1h["ts_ms"].iloc[i_close]),
                hold_duration_sec=3 * 3600.0,
                entry_order_count=1,
                exit_order_count=1,
                raw_fill_count=2,
                max_qty=10.0,
                total_entry_qty=10.0,
                total_exit_qty=10.0,
                avg_entry_price=ep,
                initial_entry_price=ep,
                avg_exit_price=xp,
                peak_notional_usd=10.0 * ep,
                gross_pnl_quote=10.0 * (xp - ep),
                net_pnl_quote=10.0 * (xp - ep),
                return_pct_unlev=(xp / ep - 1.0),
            )
        )
    bundle = LedgerBundle("t1h", "test", "acc", "src", "sha", positions=positions, market_ohlcv={"BTCUSDT": df_1h})
    mk = compute_markout_and_copy_decay(bundle)
    # Sub-bar +60s/+300s/+900s MUST be gated out on 1h bars!
    assert all(r["horizon_sec"] >= 3600 for r in mk["markout_table"])
    assert all(r["source"] == "1h" for r in mk["markout_table"])
    lag_secs = [r["lag_sec"] for r in mk["copy_decay"]]
    assert 60 not in lag_secs and 300 not in lag_secs and 3600 in lag_secs
    row_1h = next(r for r in mk["copy_decay"] if r["lag_sec"] == 3600)
    # Matched denominator uses ONLY the 2 BTCUSDT positions (not all 4)!
    assert row_1h["evaluated_n"] == 2
    assert abs(row_1h["matched_base_pnl_usd"] - (positions[0].net_pnl_quote + positions[1].net_pnl_quote)) < 0.05

    # Decomposition must use 3 bars (not 180 bars!) for 3h hold on 1h bars
    forensics = run_execution_forensics(bundle)
    decomp = run_edge_decomposition_and_kill_switches(bundle, forensics, mk)
    assert decomp["entry_alpha"]["evaluated_n"] == 2


def test_logical_order_aggregation_and_coarse_tick_walk_guard():
    t0 = 1_790_000_000_000
    # 100 partial fills of 1 oid ($100 each -> 1 logical order of $10,000!)
    p_fills = [
        CanonicalFill(
            canonical_fill_id=make_canonical_id("pf", i),
            venue="hyperliquid",
            account_id="w1",
            asset_class="crypto_perp",
            raw_symbol="ETH",
            canonical_symbol="ETHUSDT",
            event_type="TRADE",
            side="BUY",
            order_type="LIMIT",
            timestamp_ms=t0,
            qty=0.05,
            price=2000.0,
            notional_quote=100.0,
            liquidity_role="MAKER",
            native_order_id="oid_big",
            seq_tiebreaker=i,
        )
        for i in range(100)
    ]
    x_fills = [
        CanonicalFill(
            canonical_fill_id=make_canonical_id("xf", i),
            venue="hyperliquid",
            account_id="w1",
            asset_class="crypto_perp",
            raw_symbol="ETH",
            canonical_symbol="ETHUSDT",
            event_type="TRADE",
            side="SELL",
            order_type="MARKET",
            timestamp_ms=t0 + 60_000,
            qty=0.05,
            price=2050.0,
            notional_quote=102.5,
            liquidity_role="TAKER",
            native_order_id="oid_exit",
            seq_tiebreaker=200 + i,
        )
        for i in range(100)
    ]
    logical_e = aggregate_fills_to_logical_orders(p_fills)
    assert len(logical_e) == 1
    assert abs(logical_e[0].notional_quote - 10_000.0) < 1e-6

    _, positions = reconstruct_round_trips_from_fills(p_fills + x_fills)
    bundle = LedgerBundle("frag", "hyperliquid", "w1", "src", "sha", fills=p_fills + x_fills, positions=positions)
    f = run_execution_forensics(bundle)
    assert abs(f["sizing_law"]["median_rung_usd"] - 10_000.0) < 1.0
    assert f["exit_slicing"]["positions_with_3plus_equal_market_clips"] == 0
    assert f["exit_slicing"]["total_close_rows"] == 1

    # Coarse $0.01 tick walk on prediction market (0.46, 0.47, 0.48 within 2s) -> NOT arithmetic wick ladder!
    walk_fills = [
        CanonicalFill(
            canonical_fill_id=make_canonical_id("wk", i),
            venue="polymarket",
            account_id="w2",
            asset_class="prediction",
            raw_symbol="tokW",
            canonical_symbol="game:Yes",
            event_type="TRADE",
            side="BUY",
            order_type="LIMIT",
            timestamp_ms=t0 + i * 500,
            qty=100.0,
            price=px,
            notional_quote=100.0 * px,
            liquidity_role="MAKER",
            seq_tiebreaker=i,
        )
        for i, px in enumerate((0.46, 0.47, 0.48))
    ]
    _, wpos = reconstruct_round_trips_from_fills(walk_fills, allow_short=False)
    wb = LedgerBundle("walk", "polymarket", "w2", "src", "sha", fills=walk_fills, positions=wpos)
    wf = run_execution_forensics(wb)
    assert wf["ladder_and_ticks"]["arithmetic_exact"] == 0
    assert wf["ladder_and_ticks"]["coarse_tick_walks"] == 1


def test_global_chronological_purged_cv_causal_anchor_and_short_rules_preserved():
    t0 = 1_790_000_000_000
    # 3 symbols sharing timestamps -> verifies cross-sectional rank feature & global time sort!
    ohlcv = {
        f"SYM{k}USDT": _make_ohlcv(t0, 600, 60_000, base_px=100.0 + k * 10, seed=10 + k)
        for k in range(3)
    }
    # Put a giant wick spike on bar idx=100 ONLY (closes[99]=~100, closes[100]=115)
    df0 = ohlcv["SYM0USDT"].copy()
    df0.loc[100, "close"] = float(df0.loc[99, "close"]) * 1.15
    df0.loc[100, "high"] = float(df0.loc[99, "close"]) * 1.16
    ohlcv["SYM0USDT"] = df0

    # Passive anchor tournament placed mid-bar 100 MUST reference closes[99], NOT closes[100]!
    positions = []
    for k in range(8):
        b_i = 100 + k * 40
        ref_prev = float(df0["close"].iloc[b_i - 1])
        place_ms = int(df0["ts_ms"].iloc[b_i]) + 15_000
        limit_px = ref_prev * 1.10  # Exact +10% above completed bar b_i - 1!
        ef = CanonicalFill(
            canonical_fill_id=make_canonical_id("anc", k),
            venue="test",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="SYM0USDT",
            canonical_symbol="SYM0USDT",
            event_type="TRADE",
            side="SELL",
            order_type="LIMIT",
            order_time_ms=place_ms,
            timestamp_ms=place_ms + 120_000,
            qty=10.0,
            price=limit_px,
            notional_quote=10.0 * limit_px,
            liquidity_role="MAKER",
            seq_tiebreaker=k,
        )
        positions.append(
            CanonicalPosition(
                round_trip_id=f"anc_{k}",
                venue="test",
                account_id="acc",
                asset_class="crypto_perp",
                canonical_symbol="SYM0USDT",
                direction="SHORT",
                status="CLOSED",
                open_ts_ms=place_ms + 120_000,
                close_ts_ms=place_ms + 300_000,
                hold_duration_sec=180.0,
                entry_order_count=1,
                exit_order_count=1,
                raw_fill_count=1,
                max_qty=10.0,
                total_entry_qty=10.0,
                total_exit_qty=10.0,
                avg_entry_price=limit_px,
                initial_entry_price=limit_px,
                avg_exit_price=ref_prev * 1.02,
                peak_notional_usd=10.0 * limit_px,
                gross_pnl_quote=10.0 * (limit_px - ref_prev * 1.02),
                net_pnl_quote=10.0 * (limit_px - ref_prev * 1.02),
                return_pct_unlev=0.07,
                reconciled_fills=[ef],
            )
        )
    bundle = LedgerBundle("anc_test", "test", "acc", "src", "sha", positions=positions, market_ohlcv=ohlcv)
    anc = _run_passive_ladder_anchor_tournament(bundle)
    assert anc["applicable"] is True
    # Must measure ~10.0% offset against completed bar closes[idx-1], NOT corrupted by bar 100's +15% spike!
    assert abs(anc["median_near_offset_pct"] - 10.0) < 0.05

    # Sparse feature with zero IQR must return dcr_iqr_ratio = None (no 1e7 blowup!)
    rng = np.random.default_rng(42)
    n_tot = 400
    ts_arr = t0 + np.arange(n_tot, dtype=np.int64) * 60_000
    sparse_col = np.zeros(n_tot)
    sparse_col[::10] = 1.0  # 90% zeros -> IQR == 0!
    sig_col = rng.normal(0, 1, n_tot)
    y_arr = np.zeros(n_tot, dtype=int)
    pos_idx = np.arange(20, n_tot, 16)
    y_arr[pos_idx] = 1
    sig_col[pos_idx] += 2.5
    X_mat = np.column_stack([sparse_col, sig_col])
    res_obs = _evaluate_direction_observability(ts_arr, X_mat, y_arr, ["sparse_feat", "sig_feat"])
    assert res_obs["status"] == "OK"
    sp_row = next(r for r in res_obs["top_features"] if r["feature"] == "sparse_feat")
    assert sp_row["dcr_iqr_ratio"] is None

    # SHORT entry rules MUST NOT be truncated away by flat `[:3]`!
    fake_entry_rev = {
        "sparse_candidate_rules": [
            {"direction": "LONG", "rule": "f1 >= 1", "score": 1.0},
            {"direction": "LONG", "rule": "f2 >= 1", "score": 0.9},
            {"direction": "LONG", "rule": "f3 >= 1", "score": 0.8},
            {"direction": "SHORT", "rule": "f1 <= -1", "score": 1.2},
            {"direction": "SHORT", "rule": "f2 <= -1", "score": 1.1},
        ]
    }
    forensics = run_execution_forensics(bundle)
    botness = {"primary_archetype": "passive_wick_ladder", "runner_up_archetype": "mean_reversion_oscillator"}
    spec = synthesize_faithful_vs_hardened_spec(bundle, forensics, botness, fake_entry_rev, {"stop_loss_audit": {}})
    dirs = {r["direction"] for r in spec["best_inferred_entry_rules"]}
    assert "LONG" in dirs and "SHORT" in dirs
    assert len(spec["best_inferred_entry_rules_by_direction"]["SHORT"]) == 2

    # Exit tournament includes H6_atr_trail and real H3_mean_reversion_ema20
    extra_pos = positions + [
        CanonicalPosition(
            round_trip_id=f"ex_{m}",
            venue="test",
            account_id="acc",
            asset_class="crypto_perp",
            canonical_symbol="SYM0USDT",
            direction="LONG",
            status="CLOSED",
            open_ts_ms=int(df0["ts_ms"].iloc[120 + m * 30]),
            close_ts_ms=int(df0["ts_ms"].iloc[130 + m * 30]),
            hold_duration_sec=600.0,
            entry_order_count=1,
            exit_order_count=1,
            raw_fill_count=2,
            max_qty=10.0,
            total_entry_qty=10.0,
            total_exit_qty=10.0,
            avg_entry_price=float(df0["open"].iloc[120 + m * 30]),
            initial_entry_price=float(df0["open"].iloc[120 + m * 30]),
            avg_exit_price=float(df0["close"].iloc[130 + m * 30]),
            peak_notional_usd=1000.0,
            gross_pnl_quote=10.0,
            net_pnl_quote=10.0,
            return_pct_unlev=0.01,
        )
        for m in range(5)
    ]
    b2 = LedgerBundle("ex_test", "test", "acc", "src", "sha", positions=extra_pos, market_ohlcv=ohlcv)
    ex_res = run_exit_and_risk_reverse(b2, run_execution_forensics(b2), botness, fake_entry_rev)
    rule_names = {r["rule"] for r in ex_res["tournament"]}
    assert "H6_atr_trail" in rule_names
    assert "H3_mean_reversion_ema20" in rule_names


def test_sharded_trades_over_200_positions_and_review_zero_gap_filter(tmp_path: Path):
    t0 = 1_790_000_000_000
    positions = []
    for i in range(250):
        open_ms = t0 + i * 3_600_000
        positions.append(
            CanonicalPosition(
                round_trip_id=f"sh_{i}",
                venue="binance_copy",
                account_id="acc_big",
                asset_class="crypto_perp",
                canonical_symbol=f"SYM{i % 10}USDT",
                direction="LONG" if i % 2 == 0 else "SHORT",
                status="CLOSED",
                open_ts_ms=open_ms,
                close_ts_ms=open_ms + 1_800_000,
                hold_duration_sec=1800.0,
                entry_order_count=0,
                exit_order_count=0,
                raw_fill_count=0,
                max_qty=10.0,
                total_entry_qty=10.0,
                total_exit_qty=10.0,
                avg_entry_price=100.0,
                avg_exit_price=101.0 if i % 2 == 0 else 99.0,
                peak_notional_usd=1000.0,
                gross_pnl_quote=10.0,
                net_pnl_quote=10.0,
                return_pct_unlev=0.01,
            )
        )
    eq = reconstruct_equity_rollback(positions, [], initial_balance_usd=50_000.0)
    bundle = LedgerBundle(
        name="large_sharded",
        venue="binance_copy",
        account_id="acc_big",
        source_path="test",
        source_sha256="abc123",
        positions=positions,
        equity_curve=eq,
        metadata={
            "reconcile_summary": {
                "total_orders": 0,
                "linked_orders": 0,
                "unmatched_orders": 0,
                "total_positions": 250,
                "covered_positions": 0,
                "uncovered_positions": 250,
                "fully_reconciled_positions": 0,
                "residuals_count": 1,
                "residuals": [{"symbol": "NOISEUSDT", "entry_gap": 0.0, "exit_gap": 0.0}],
            }
        },
    )
    out = tmp_path / "sharded_out"
    res = dissect_bundle(bundle, out)
    assert res["validation"]["ok"], res["validation"]["errors"]
    assert not (out / "strategy" / "trades.md").exists()
    assert (out / "strategy" / "campaigns.md").exists()
    shards = sorted((out / "strategy" / "trades").glob("*.md"))
    assert len(shards) == 2
    assert validate_strategy_package(out)["ok"]

    # review.py must skip zero-gap residual noise and warn on 0 orders + NO_OHLCV_DATA!
    tasks = generate_review_tasks(out)
    cats = {t["category"] for t in tasks["tasks"]}
    assert "order_reconciliation_gap" not in cats
    assert "data_completeness" in cats


def test_long_only_rotational_cross_sectional_botness_and_discretionary_whale_reject():
    # 1. Position-only fixed-K=5 daily 01:20 UTC equal-weight (20% equity) rotational portfolio across 15 symbols
    day0 = 1_790_035_200_000  # 00:00 UTC
    phase_ms = 80 * 60_000  # 01:20 UTC (non-midnight!)
    eq_val = 100_000.0
    positions = []
    syms = [f"ALT{i}USDT" for i in range(15)]
    for d in range(20):
        open_ts = day0 + d * 86_400_000 + phase_ms
        close_ts = open_ts + 86_400_000 - 10_000
        slot_ntl = eq_val * 0.20
        for k in range(5):
            sym = syms[(d * 2 + k) % len(syms)]
            pnl = slot_ntl * (0.015 if (d + k) % 3 != 0 else -0.008)
            positions.append(
                CanonicalPosition(
                    round_trip_id=f"xs_{d}_{k}",
                    venue="binance_copy",
                    account_id="xs_bot",
                    asset_class="crypto_perp",
                    canonical_symbol=sym,
                    direction="LONG",
                    status="CLOSED",
                    open_ts_ms=open_ts + k * 5_000,
                    close_ts_ms=close_ts + k * 2_000,
                    hold_duration_sec=86_390.0,
                    entry_order_count=0,
                    exit_order_count=0,
                    raw_fill_count=0,
                    max_qty=slot_ntl / 100.0,
                    total_entry_qty=slot_ntl / 100.0,
                    total_exit_qty=slot_ntl / 100.0,
                    avg_entry_price=100.0,
                    avg_exit_price=100.0 * (1.0 + pnl / slot_ntl),
                    peak_notional_usd=slot_ntl,
                    gross_pnl_quote=pnl,
                    net_pnl_quote=pnl,
                    return_pct_unlev=pnl / slot_ntl,
                )
            )
            eq_val += pnl
    eq = reconstruct_equity_rollback(positions, [], initial_balance_usd=100_000.0)
    b_xs = LedgerBundle("xs_rot", "binance_copy", "xs_bot", "src", "sha", positions=positions, equity_curve=eq)
    f_xs = run_execution_forensics(b_xs)
    mk_xs = compute_markout_and_copy_decay(b_xs)
    dc_xs = run_edge_decomposition_and_kill_switches(b_xs, f_xs, mk_xs)
    bot_xs = score_botness_and_archetype(b_xs, f_xs, mk_xs, dc_xs)
    assert bot_xs["verdict"] == "CONFIRMED_SYSTEMATIC_BOT"
    assert bot_xs["primary_archetype"] == "cross_sectional_stat_arb"
    assert bot_xs.get("portfolio_style") == "long_only_rotational"
    assert f_xs["sizing_law"]["dominant_sizing_law"] == "constant_equity_fraction"
    assert f_xs["portfolio_waves"]["fixed_k_mode"] == 5
    assert f_xs["portfolio_waves"]["fixed_k_concurrency_purity"] >= 0.90

    # 2. Fragmented-fill discretionary whale (8 closed trades over 120 days, 400 partial fills across 16 oids)
    rng = np.random.default_rng(123)
    w_fills = []
    seq = 0
    for i in range(8):
        ot = day0 + i * 15 * 86_400_000 + int(rng.integers(0, 70_000_000))
        ct = ot + int(rng.integers(20_000_000, 120_000_000))
        ntl_tot = float(rng.uniform(50_000, 900_000))
        ep = 2000.0
        xp = 2060.0 if i % 2 == 0 else 1980.0
        qty_tot = ntl_tot / ep
        for j in range(25):
            w_fills.append(
                CanonicalFill(
                    canonical_fill_id=make_canonical_id("wh_e", seq),
                    venue="hyperliquid",
                    account_id="whale",
                    asset_class="crypto_perp",
                    raw_symbol="ETH",
                    canonical_symbol="ETHUSDT",
                    event_type="TRADE",
                    side="BUY",
                    order_type="MARKET",
                    timestamp_ms=ot,
                    qty=qty_tot / 25.0,
                    price=ep,
                    notional_quote=ntl_tot / 25.0,
                    liquidity_role="TAKER",
                    native_order_id=f"wo_e_{i}",
                    seq_tiebreaker=seq,
                )
            )
            seq += 1
        for j in range(25):
            w_fills.append(
                CanonicalFill(
                    canonical_fill_id=make_canonical_id("wh_x", seq),
                    venue="hyperliquid",
                    account_id="whale",
                    asset_class="crypto_perp",
                    raw_symbol="ETH",
                    canonical_symbol="ETHUSDT",
                    event_type="TRADE",
                    side="SELL",
                    order_type="LIMIT",
                    timestamp_ms=ct,
                    qty=qty_tot / 25.0,
                    price=xp,
                    notional_quote=(qty_tot / 25.0) * xp,
                    liquidity_role="MAKER",
                    native_order_id=f"wo_x_{i}",
                    seq_tiebreaker=seq,
                )
            )
            seq += 1
    nf, wpos = reconstruct_round_trips_from_fills(w_fills)
    weq = reconstruct_equity_rollback(wpos, [], initial_balance_usd=1_000_000.0)
    b_wh = LedgerBundle("whale", "hyperliquid", "whale", "src", "sha", fills=nf, positions=wpos, equity_curve=weq)
    f_wh = run_execution_forensics(b_wh)
    mk_wh = compute_markout_and_copy_decay(b_wh)
    dc_wh = run_edge_decomposition_and_kill_switches(b_wh, f_wh, mk_wh)
    bot_wh = score_botness_and_archetype(b_wh, f_wh, mk_wh, dc_wh)
    assert bot_wh["verdict"] == "DISCRETIONARY_NO_BOT_FINGERPRINT"
    assert bot_wh["primary_archetype"] == "discretionary_or_unobservable"


def test_windowed_daily_twr_excludes_pre_window_transfers_and_keeps_in_window_dormant_days(tmp_path: Path):
    # Pre-window deposit 365 days BEFORE trading starts must NOT pollute calendar_days / Sharpe / DSR T!
    pre_day_ms = 1_756_684_800_000  # 2025-09-01 00:00 UTC
    win_start_ms = pre_day_ms + 365 * 86_400_000  # 2026-09-01 00:00 UTC
    positions = []
    # 6 trades spread across a 30-day window (2026-09-01 .. 2026-09-30) with dormant days in between
    for k in range(6):
        ot = win_start_ms + (k * 5) * 86_400_000 + 3_600_000
        ct = ot + 7_200_000
        pnl = 400.0 if k != 2 else -120.0
        positions.append(
            CanonicalPosition(
                round_trip_id=f"win_{k}",
                venue="binance_copy",
                account_id="acc",
                asset_class="crypto_perp",
                canonical_symbol="BTCUSDT",
                direction="LONG",
                status="CLOSED",
                open_ts_ms=ot,
                close_ts_ms=ct,
                hold_duration_sec=7200.0,
                entry_order_count=0,
                exit_order_count=0,
                raw_fill_count=0,
                max_qty=0.1,
                total_entry_qty=0.1,
                total_exit_qty=0.1,
                avg_entry_price=50_000.0,
                avg_exit_price=50_000.0 + pnl / 0.1,
                peak_notional_usd=5_000.0,
                gross_pnl_quote=pnl,
                net_pnl_quote=pnl,
                return_pct_unlev=pnl / 5_000.0,
            )
        )
    # Build equity curve that explicitly starts 1 year early due to an old historical deposit
    eq_curve = [
        EquityPoint(timestamp_ms=pre_day_ms - 1, equity_usd=10_000.0, cum_pnl_usd=0.0, roi_pct=0.0, twr_index=1.0),
        EquityPoint(timestamp_ms=pre_day_ms, equity_usd=20_000.0, cum_pnl_usd=0.0, roi_pct=0.0, twr_index=1.0),
    ]
    twr = 1.0
    cum = 0.0
    eq = 20_000.0
    for p in positions:
        twr *= 1.0 + p.net_pnl_quote / eq
        eq += p.net_pnl_quote
        cum += p.net_pnl_quote
        eq_curve.append(
            EquityPoint(
                timestamp_ms=int(p.close_ts_ms or p.open_ts_ms),
                equity_usd=eq,
                cum_pnl_usd=cum,
                roi_pct=(twr - 1.0) * 100.0,
                twr_index=twr,
            )
        )

    bundle = LedgerBundle("win_twr", "binance_copy", "acc", "src", "sha", positions=positions, equity_curve=eq_curve)
    _, daily_rets, active_days, cal_days, mdd = extract_windowed_daily_twr(bundle)
    assert active_days == 6
    assert 25 <= cal_days <= 30  # Strictly inside [2026-09-01..2026-09-26], NOT 390+ days!
    assert len(daily_rets) == cal_days
    assert mdd < 0.0

    res = dissect_bundle(bundle, tmp_path / "win_twr_out")
    assert res["forensics"]["headline"]["calendar_days"] == cal_days
    assert res["dsr"]["T"] == cal_days
    assert res["forensics"]["headline"]["daily_sharpe_ann"] > 3.0


def test_copy_decay_fill_by_fill_prevents_pyramided_lump_sum_inflation():
    t0 = 1_790_000_000_000
    step_ms = 900_000  # 15m bars
    # Smooth linear downtrend: 100 -> 80 over 40 bars (0.5 per bar)
    n = 40
    px_arr = np.linspace(100.0, 80.5, n)
    df_15m = pd.DataFrame(
        {
            "ts_ms": t0 + np.arange(n, dtype=np.int64) * step_ms,
            "open": px_arr,
            "high": px_arr + 0.2,
            "low": px_arr - 0.2,
            "close": px_arr - 0.1,
            "volume": np.full(n, 5000.0),
        }
    )
    # Multi-leg pyramided & partially-trimmed SHORT where cumulative exit qty (25) = 2.5x peak qty (10)!
    # Leg 1: SELL 10 @ bar 2 (99.0), BUY 10 @ bar 10 (95.0) -> +$40
    # Leg 2 (re-add inside same campaign): SELL 10 @ bar 12 (94.0), BUY 5 @ bar 18 (91.0) -> +$15
    # Leg 3: SELL 5 @ bar 20 (90.0), BUY 10 @ bar 28 (86.0) -> +$45  (Total exact PnL = +$100)
    fill_specs = [
        ("SELL", 2, 10.0),
        ("BUY", 10, 10.0),
        ("SELL", 12, 10.0),
        ("BUY", 18, 5.0),
        ("SELL", 20, 5.0),
        ("BUY", 28, 10.0),
    ]
    r_fills = []
    for idx, (side, bi, qty) in enumerate(fill_specs):
        p_val = float(df_15m["open"].iloc[bi])
        r_fills.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id("pyr", idx),
                venue="binance_copy",
                account_id="acc",
                asset_class="crypto_perp",
                raw_symbol="BTCUSDT",
                canonical_symbol="BTCUSDT",
                event_type="TRADE",
                side=side,
                order_type="MARKET",
                timestamp_ms=int(df_15m["ts_ms"].iloc[bi]),
                qty=qty,
                price=p_val,
                notional_quote=qty * p_val,
                seq_tiebreaker=idx,
            )
        )
    e_val = sum(f.qty * f.price for f in r_fills if f.side == "SELL")
    x_val = sum(f.qty * f.price for f in r_fills if f.side == "BUY")
    true_pnl = e_val - x_val  # Exact SHORT PnL across all partial entries/exits!

    pos = CanonicalPosition(
        round_trip_id="pyr_btc",
        venue="binance_copy",
        account_id="acc",
        asset_class="crypto_perp",
        canonical_symbol="BTCUSDT",
        direction="SHORT",
        status="CLOSED",
        open_ts_ms=int(df_15m["ts_ms"].iloc[2]),
        close_ts_ms=int(df_15m["ts_ms"].iloc[28]),
        hold_duration_sec=26 * 900.0,
        entry_order_count=3,
        exit_order_count=3,
        raw_fill_count=6,
        max_qty=10.0,
        total_entry_qty=25.0,
        total_exit_qty=25.0,
        avg_entry_price=e_val / 25.0,
        initial_entry_price=float(df_15m["open"].iloc[2]),
        avg_exit_price=x_val / 25.0,
        peak_notional_usd=10.0 * (e_val / 25.0),  # Peak notional = ~$952 vs cumulative turnover $2,380!
        gross_pnl_quote=true_pnl,
        net_pnl_quote=true_pnl,
        return_pct_unlev=true_pnl / e_val,
        reconciled_fills=r_fills,
    )
    bundle = LedgerBundle("pyr_cd", "binance_copy", "acc", "src", "sha", fills=r_fills, positions=[pos], market_ohlcv={"BTCUSDT": df_15m})
    mk = compute_markout_and_copy_decay(bundle)
    row_900 = next(r for r in mk["copy_decay"] if r["lag_sec"] == 900)
    # Fill-by-fill delayed replay must stay close to true PnL (~1.0x), NEVER explode to >2.0x lump-sum artifact!
    assert 0.80 <= row_900["retention"] <= 1.15

    # Position-only fallback (no reconciled_fills) uses peak_notional_usd, NOT cumulative turnover 25 * avg_entry!
    pos_only = CanonicalPosition(**{**pos.__dict__, "reconciled_fills": []})
    b2 = LedgerBundle("pyr_po", "binance_copy", "acc", "src", "sha", positions=[pos_only], market_ohlcv={"BTCUSDT": df_15m})
    mk2 = compute_markout_and_copy_decay(b2)
    row_po = next(r for r in mk2["copy_decay"] if r["lag_sec"] == 900)
    assert row_po["net_pnl_usd"] < true_pnl * 1.5


def test_writer_never_emits_none_unit_typos_in_markdown(tmp_path: Path):
    t0 = 1_790_000_000_000
    pos = CanonicalPosition(
        round_trip_id="nu1",
        venue="binance_copy",
        account_id="acc",
        asset_class="crypto_perp",
        canonical_symbol="BTCUSDT",
        direction="LONG",
        status="CLOSED",
        open_ts_ms=t0,
        close_ts_ms=t0 + 3_600_000,
        hold_duration_sec=3600.0,
        entry_order_count=0,
        exit_order_count=0,
        raw_fill_count=0,
        max_qty=0.1,
        total_entry_qty=0.1,
        total_exit_qty=0.1,
        avg_entry_price=50_000.0,
        avg_exit_price=51_000.0,
        peak_notional_usd=5_000.0,
        gross_pnl_quote=100.0,
        net_pnl_quote=100.0,
        return_pct_unlev=0.02,
    )
    eq = reconstruct_equity_rollback([pos], [], initial_balance_usd=20_000.0)
    bundle = LedgerBundle("none_fmt", "binance_copy", "acc", "src", "sha", positions=[pos], equity_curve=eq)
    out = tmp_path / "none_fmt_out"
    res = dissect_bundle(bundle, out)
    assert res["validation"]["ok"], res["validation"]["errors"]
    for md in [out / "STRATEGY.md", *(out / "strategy").rglob("*.md")]:
        txt = md.read_text(encoding="utf-8")
        assert "Nones" not in txt, f"Found 'Nones' in {md}"
        assert "None%" not in txt, f"Found 'None%' in {md}"
        assert "Nonex" not in txt, f"Found 'Nonex' in {md}"

