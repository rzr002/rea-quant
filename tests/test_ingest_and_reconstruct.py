"""Tests for multi-venue ingestion, flip-splitting, order grouping, and timestamp normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rea_quant.ingest import load_csv_ledger, load_hyperliquid_dir, load_polymarket_dir
from rea_quant.ingest.market_data import normalize_timestamp_col
from rea_quant.ingest.reconstruct import reconstruct_round_trips_from_fills
from rea_quant.schema import CanonicalFill, make_canonical_id


def test_atomic_long_to_short_flip_split_and_fee_allocation():
    fills = [
        CanonicalFill(
            canonical_fill_id=make_canonical_id("t", 1),
            venue="test",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="BTCUSDT",
            canonical_symbol="BTCUSDT",
            event_type="TRADE",
            side="BUY",
            timestamp_ms=1_700_000_000_000,
            qty=1.0,
            price=50_000.0,
            notional_quote=50_000.0,
            fee_quote=20.0,
            native_order_id="o1",
            seq_tiebreaker=1,
        ),
        # Single SELL 2.5 BTC flips +1.0 LONG -> -1.5 SHORT
        CanonicalFill(
            canonical_fill_id=make_canonical_id("t", 2),
            venue="test",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="BTCUSDT",
            canonical_symbol="BTCUSDT",
            event_type="TRADE",
            side="SELL",
            timestamp_ms=1_700_000_060_000,
            qty=2.5,
            price=51_000.0,
            notional_quote=127_500.0,
            fee_quote=50.0,
            native_order_id="o2",
            seq_tiebreaker=2,
        ),
        # Close the -1.5 SHORT
        CanonicalFill(
            canonical_fill_id=make_canonical_id("t", 3),
            venue="test",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="BTCUSDT",
            canonical_symbol="BTCUSDT",
            event_type="TRADE",
            side="BUY",
            timestamp_ms=1_700_000_120_000,
            qty=1.5,
            price=50_000.0,
            notional_quote=75_000.0,
            fee_quote=30.0,
            native_order_id="o3",
            seq_tiebreaker=3,
        ),
    ]
    norm, positions = reconstruct_round_trips_from_fills(fills)
    assert len(norm) == 4  # flip fill split into 2 legs
    assert len(positions) == 2
    assert positions[0].direction == "LONG"
    assert abs(positions[0].gross_pnl_quote - 1000.0) < 1e-6
    assert abs(positions[0].total_fees_quote - (20.0 + 50.0 * (1.0 / 2.5))) < 1e-6
    assert positions[1].direction == "SHORT"
    assert abs(positions[1].gross_pnl_quote - 1500.0) < 1e-6
    assert abs(positions[1].total_fees_quote - (50.0 * (1.5 / 2.5) + 30.0)) < 1e-6


def test_binance_spot_unit_suffix_csv_and_microsecond_ts(tmp_path: Path):
    csv_file = tmp_path / "binance_spot.csv"
    csv_file.write_text(
        "Date(UTC),Pair,Side,Price,Executed,Amount,Fee\n"
        "2026-01-01 00:00:00,BTCUSDT,BUY,50000,0.05BTC,\"2,500.00USDT\",0.00005BTC\n"
        "2026-01-01 01:00:00,BTCUSDT,SELL,51000,0.05BTC,\"2,550.00USDT\",2.55USDT\n",
        encoding="utf-8",
    )
    bundle = load_csv_ledger(csv_file)
    assert len(bundle.positions) == 1
    p = bundle.positions[0]
    assert p.canonical_symbol == "BTCUSDT"
    assert abs(p.gross_pnl_quote - 50.0) < 1e-6
    # Fee on buy: 0.00005 BTC * 50000 = 2.5 USDT; sell fee = 2.55 USDT
    assert abs(p.total_fees_quote - 5.05) < 1e-6

    s = pd.Series([1_700_000_000, 1_700_000_000_000, 1_700_000_000_000_000])
    out = normalize_timestamp_col(s)
    assert list(out) == [1_700_000_000_000, 1_700_000_000_000, 1_700_000_000_000]


def test_hyperliquid_fee_includes_builder_fee_and_polymarket_v2_activity(tmp_path: Path):
    # Hyperliquid fixture verifying builderFee is NOT double-subtracted
    hl_dir = tmp_path / "hl"
    hl_dir.mkdir()
    (hl_dir / "hl_fills.json").write_text(
        json.dumps(
            [
                {
                    "coin": "BTC",
                    "px": "44851.0",
                    "sz": "0.02185",
                    "side": "B",
                    "time": 1797580050736,
                    "closedPnl": "0.0",
                    "oid": 1,
                    "crossed": True,
                    "fee": "0.766355",
                    "builderFee": "0.342998",
                    "tid": 1001,
                },
                {
                    "coin": "BTC",
                    "px": "45851.0",
                    "sz": "0.02185",
                    "side": "A",
                    "time": 1797583650736,
                    "closedPnl": "21.85",
                    "oid": 2,
                    "crossed": False,
                    "fee": "0.10",
                    "builderFee": "0.02",
                    "tid": 1002,
                },
            ]
        ),
        encoding="utf-8",
    )
    hl_bundle = load_hyperliquid_dir(hl_dir)
    assert len(hl_bundle.positions) == 1
    assert abs(hl_bundle.positions[0].total_fees_quote - 0.866355) < 1e-6

    # Polymarket v2 fixture verifying implied fee & REDEEM closing
    poly_dir = tmp_path / "poly"
    poly_dir.mkdir()
    (poly_dir / "poly_activity.json").write_text(
        json.dumps(
            [
                {
                    "proxy_wallet": "0xabc",
                    "timestamp": 1797580000,
                    "condition_id": "0x01",
                    "type": "TRADE",
                    "size": 10.0,
                    "usdc_size": 4.66,
                    "price": 0.46,
                    "token_id": "52170048248700000000000000001",
                    "side": "BUY",
                    "outcome_index": 1,
                    "slug": "test-mkt",
                    "event_slug": "test-evt",
                    "outcome": "Yes",
                    "transaction_hash": "0x1",
                },
                {
                    "proxy_wallet": "0xabc",
                    "timestamp": 1797666400,
                    "condition_id": "0x01",
                    "type": "REDEEM",
                    "size": 10.0,
                    "usdc_size": 10.0,
                    "price": 1.0,
                    "token_id": "52170048248700000000000000001",
                    "side": "SELL",
                    "outcome_index": 1,
                    "slug": "test-mkt",
                    "event_slug": "test-evt",
                    "outcome": "Yes",
                    "transaction_hash": "0x2",
                },
            ]
        ),
        encoding="utf-8",
    )
    poly_bundle = load_polymarket_dir(poly_dir)
    assert len(poly_bundle.positions) == 1
    assert abs(poly_bundle.positions[0].total_fees_quote - 0.06) < 1e-6
    assert abs(poly_bundle.positions[0].net_pnl_quote - (5.40 - 0.06)) < 1e-6
