"""Focused v0.4.0 unit & anti-lookahead regression tests covering mandatory invariants M-01..M-06."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from rea_quant.cli import main as cli_main
from rea_quant.forensics.feasibility import compute_feasibility_and_barriers
from rea_quant.ingest import load_ledger
from rea_quant.ingest import hyperliquid as hl_mod
from rea_quant.ingest import market_data as mkt_mod
from rea_quant.ingest import okx_copy as okx_mod
from rea_quant.reverse.kernels.asymmetric_cta import run_asymmetric_cta_kernel
from rea_quant.reverse.kernels.cross_sectional import run_cross_sectional_kernel
from rea_quant.reverse.kernels.passive_wick_ladder import run_passive_wick_ladder_kernel
from rea_quant.reverse.replicate import run_replication
from rea_quant.schema import CanonicalPosition, LedgerBundle


def _make_ohlcv_df(
    start_ms: int,
    n_bars: int,
    bar_ms: int = 3_600_000,
    base_px: float = 100.0,
    drift_per_bar: float = 0.001,
    wave_amp: float = 0.015,
    wick_pct: float = 0.005,
    volume: float = 1_000.0,
    funding_rate: float | None = None,
) -> pd.DataFrame:
    ts = np.arange(n_bars, dtype=np.int64) * bar_ms + start_ms
    idx = np.arange(n_bars, dtype=float)
    closes = base_px * np.exp(drift_per_bar * idx) * (1.0 + wave_amp * np.sin(idx / 6.0))
    opens = np.concatenate([[closes[0]], closes[:-1]])
    highs = np.maximum(opens, closes) * (1.0 + wick_pct)
    lows = np.minimum(opens, closes) * (1.0 - wick_pct)
    vols = np.full(n_bars, volume, dtype=float)
    qvs = vols * closes
    df = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
            "quote_volume": qvs,
        }
    )
    if funding_rate is not None:
        df["funding_rate"] = float(funding_rate)
    df.attrs["bar_interval_sec"] = bar_ms / 1000.0
    return df


def _make_pos(
    round_trip_id: str,
    venue: str,
    account_id: str,
    symbol: str,
    raw_symbol: str,
    open_ts_ms: int,
    close_ts_ms: int,
    avg_entry: float = 100.0,
    avg_exit: float = 102.0,
    net_pnl: float = 1.9,
) -> CanonicalPosition:
    return CanonicalPosition(
        round_trip_id=round_trip_id,
        venue=venue,
        account_id=account_id,
        asset_class="crypto_perp",
        canonical_symbol=symbol,
        raw_symbol=raw_symbol,
        direction="LONG",
        status="CLOSED",
        open_ts_ms=open_ts_ms,
        close_ts_ms=close_ts_ms,
        hold_duration_sec=max(0.0, (close_ts_ms - open_ts_ms) / 1000.0),
        entry_order_count=1,
        exit_order_count=1,
        raw_fill_count=2,
        max_qty=1.0,
        total_entry_qty=1.0,
        total_exit_qty=1.0,
        avg_entry_price=avg_entry,
        avg_exit_price=avg_exit,
        peak_notional_usd=avg_entry,
        gross_pnl_quote=avg_exit - avg_entry,
        net_pnl_quote=net_pnl,
    )


# ---------------------------------------------------------------------------
# M-01: Native Unauthenticated OKX Copy-Trade Ingest Connector
# ---------------------------------------------------------------------------


def test_m01_okx_copy_ingest_ctval_and_auto_detect(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert okx_mod.normalize_okx_symbol("BTC-USDT-SWAP") == "BTCUSDT"
    assert okx_mod.normalize_okx_symbol("ETH-USD-SWAP") == "ETHUSD"

    # Part A: Mock fetch_okx_copy_trader pagination + 4 public v5 endpoints
    calls: list[str] = []

    def _fake_okx_get(url: str, **_kwargs: Any) -> dict[str, Any]:
        calls.append(url)
        if "/public/instruments" in url:
            return {
                "code": "0",
                "data": [
                    {
                        "instId": "BTC-USDT-SWAP",
                        "ctVal": "0.01",
                        "ctMult": "1",
                        "ctValCcy": "BTC",
                        "settleCcy": "USDT",
                        "tickSz": "0.1",
                        "lotSz": "1",
                    },
                    {
                        "instId": "ETH-USD-SWAP",
                        "ctVal": "10",
                        "ctMult": "1",
                        "ctValCcy": "USD",
                        "settleCcy": "ETH",
                        "tickSz": "0.01",
                        "lotSz": "1",
                    },
                ],
            }
        if "/public-subpositions-history" in url:
            if "after=sp_100" in url:
                return {
                    "code": "0",
                    "data": [
                        {
                            "subPosId": "sp_100",  # duplicate across page boundary -> deduped
                            "instId": "BTC-USDT-SWAP",
                            "posSide": "long",
                            "subPos": "50",
                            "openAvgPx": "100000",
                            "closeAvgPx": "102000",
                            "openTime": "1735689600000",
                            "closeTime": "1735776000000",
                            "pnl": "990",
                            "pnlRatio": "0.10",
                            "lever": "5",
                        },
                        {
                            "subPosId": "sp_101",
                            "instId": "ETH-USD-SWAP",
                            "posSide": "short",
                            "subPos": "100",  # 100 contracts * 10 USD = 1,000 USD notional
                            "openAvgPx": "2000",
                            "closeAvgPx": "1900",
                            "openTime": "1735780000000",
                            "closeTime": "1735800000000",
                            "pnl": "48",
                            "pnlRatio": "0.05",
                            "lever": "2",
                        },
                        {
                            "subPosId": "sp_102",
                            "instId": "BTC-USDT-SWAP",
                            "posSide": "net",
                            "subPos": "-20",  # negative subPos -> SHORT
                            "openAvgPx": "101000",
                            "closeAvgPx": "",
                            "openTime": "1735810000000",
                            "closeTime": "",
                            "pnl": "0",
                            "lever": "3",
                        },
                    ],
                }
            # Page 1: 100 rows ending with sp_100 to exercise `after` cursor pagination
            page1 = [
                {
                    "subPosId": f"sp_{i:03d}",
                    "instId": "BTC-USDT-SWAP",
                    "posSide": "long",
                    "subPos": "50",  # 50 * 0.01 = 0.5 BTC -> notional $50,000
                    "openAvgPx": "100000",
                    "closeAvgPx": "102000",
                    "openTime": str(1735689600000 + i * 1000),
                    "closeTime": str(1735776000000 + i * 1000),
                    "pnl": "990",
                    "pnlRatio": "0.10",
                    "lever": "5",
                }
                for i in range(1, 101)
            ]
            return {"code": "0", "data": page1}
        if "/public-stats" in url:
            return {"code": "0", "data": [{"winRatio": "0.75"}]}
        if "/public-weekly-pnl" in url:
            return {"code": "0", "data": [{"pnl": "1200"}]}
        return {"code": "0", "data": []}

    monkeypatch.setattr(okx_mod, "_okx_get_json", _fake_okx_get)
    fetched_dir = okx_mod.fetch_okx_copy_trader("TESTCODE123", tmp_path / "okx_trader", max_pages=5, sleep_sec=0.0)

    assert (fetched_dir / "okx_instruments.json").exists()
    assert (fetched_dir / "okx_positions.json").exists()
    assert (fetched_dir / "okx_stats.json").exists()
    assert (fetched_dir / "okx_weekly_pnl.json").exists()
    assert (fetched_dir / "okx_meta.json").exists()
    assert any("after=sp_100" in u for u in calls)

    # Part B: Auto-detect via `load_ledger()` and verify exact `ctVal * ctMult` math
    bundle = load_ledger(fetched_dir)
    assert bundle.venue == "okx_copy"
    assert len(bundle.positions) == 102  # 100 + 2 new (sp_100 deduped!)

    by_native = {p.native_position_id: p for p in bundle.positions}
    p_btc = by_native["sp_001"]
    assert p_btc.canonical_symbol == "BTCUSDT"
    assert p_btc.direction == "LONG"
    assert p_btc.status == "CLOSED"
    assert p_btc.max_qty == pytest.approx(0.5)  # 50 * 0.01 * 1
    assert p_btc.peak_notional_usd == pytest.approx(50_000.0)
    assert p_btc.gross_pnl_quote == pytest.approx(1_000.0)  # 0.5 * (102000 - 100000)
    assert p_btc.net_pnl_quote == pytest.approx(990.0)
    assert p_btc.implied_total_cost_quote == pytest.approx(10.0)
    assert p_btc.return_pct_unlev == pytest.approx(990.0 / 50_000.0)

    p_eth = by_native["sp_101"]
    assert p_eth.canonical_symbol == "ETHUSD"
    assert p_eth.direction == "SHORT"
    assert p_eth.peak_notional_usd == pytest.approx(1_000.0)  # 100 * 10 USD
    assert p_eth.max_qty == pytest.approx(0.5)  # 1000 / 2000
    assert p_eth.gross_pnl_quote == pytest.approx(50.0)  # -0.5 * (1900 - 2000)
    assert p_eth.implied_total_cost_quote == pytest.approx(2.0)

    p_open = by_native["sp_102"]
    assert p_open.direction == "SHORT"
    assert p_open.status == "OPEN"
    assert p_open.close_ts_ms is None
    assert p_open.max_qty == pytest.approx(0.2)

    # Part C: Missing `okx_instruments.json` emits explicit metadata fallback warning
    no_inst_dir = tmp_path / "okx_no_inst"
    no_inst_dir.mkdir()
    (no_inst_dir / "okx_positions.json").write_text(
        json.dumps(
            [
                {
                    "subPosId": "s1",
                    "instId": "BTC-USDT-SWAP",
                    "posSide": "long",
                    "subPos": "10",
                    "openAvgPx": "100000",
                    "closeAvgPx": "101000",
                    "openTime": "1735689600000",
                    "closeTime": "1735700000000",
                    "pnl": "100",
                }
            ]
        ),
        encoding="utf-8",
    )
    b_fallback = load_ledger(no_inst_dir)
    assert "MISSING_OKX_INSTRUMENTS_JSON_CTVAL_FALLBACK_1" in b_fallback.metadata["okx_instruments_warnings"]


# ---------------------------------------------------------------------------
# M-02: Hyperliquid Vault Cashflows, Immutable Cursor & Funding/5k-Cap
# ---------------------------------------------------------------------------


def test_m02_hyperliquid_vault_cashflows_cursor_and_funding_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vault_addr = "0x1111111111111111111111111111111111111111"
    personal_addr = "0x2222222222222222222222222222222222222222"

    sample_fills = [
        {
            "coin": "BTC",
            "px": "100000",
            "sz": "0.1",
            "side": "B",
            "time": 1735689600000,
            "startPosition": "0",
            "closedPnl": "0",
            "fee": "2.0",
            "feeToken": "USDC",
            "crossed": True,
            "tid": 1,
            "oid": 10,
            "hash": "0xaaa",
        },
        {
            "coin": "BTC",
            "px": "101000",
            "sz": "0.1",
            "side": "A",
            "time": 1735693200000,
            "startPosition": "0.1",
            "closedPnl": "100",
            "fee": "2.0",
            "feeToken": "USDC",
            "crossed": True,
            "tid": 2,
            "oid": 11,
            "hash": "0xbbb",
        },
    ]
    sample_ledger = [
        {"time": 1735600000000, "hash": "0x1", "delta": {"type": "vaultCreate", "vault": vault_addr, "usdc": "5000.0"}},
        {"time": 1735610000000, "hash": "0x2", "delta": {"type": "vaultDeposit", "vault": vault_addr, "usdc": "2500.0"}},
        {
            "time": 1735620000000,
            "hash": "0x3",
            "delta": {
                "type": "vaultWithdraw",
                "vault": vault_addr,
                "user": personal_addr,
                "requestedUsd": "1200.0",
                "netWithdrawnUsd": "1150.0",
            },
        },
        {
            "time": 1735630000000,
            "hash": "0x4",
            "delta": {"type": "vaultDistribution", "vault": vault_addr, "usdc": "300.0"},
        },
    ]

    # Part A1: Vault perspective (`vault == address`)
    v_dir = tmp_path / "hl_vault"
    v_dir.mkdir()
    (v_dir / "hl_fills.json").write_text(json.dumps(sample_fills), encoding="utf-8")
    (v_dir / "hl_ledger_updates.json").write_text(json.dumps(sample_ledger), encoding="utf-8")
    (v_dir / "hl_meta.json").write_text(json.dumps({"address": vault_addr}), encoding="utf-8")

    b_vault = hl_mod.load_hyperliquid_dir(v_dir)
    ev_types = [c.event_type for c in b_vault.cashflows]
    assert "WITHDRAW" not in ev_types  # NEVER emit WITHDRAW!
    assert ev_types == ["DEPOSIT", "DEPOSIT", "WITHDRAWAL", "WITHDRAWAL"]
    assert [c.amount_quote for c in b_vault.cashflows] == [
        pytest.approx(5000.0),
        pytest.approx(2500.0),
        pytest.approx(-1150.0),  # prefers netWithdrawnUsd
        pytest.approx(-300.0),
    ]

    # Part A2: Personal wallet perspective (`vault != address`) flips direction signs
    p_dir = tmp_path / "hl_personal"
    p_dir.mkdir()
    (p_dir / "hl_fills.json").write_text(json.dumps(sample_fills), encoding="utf-8")
    (p_dir / "hl_ledger_updates.json").write_text(json.dumps(sample_ledger), encoding="utf-8")
    (p_dir / "hl_meta.json").write_text(json.dumps({"address": personal_addr}), encoding="utf-8")

    b_pers = hl_mod.load_hyperliquid_dir(p_dir)
    assert [c.event_type for c in b_pers.cashflows] == ["WITHDRAWAL", "WITHDRAWAL", "DEPOSIT", "DEPOSIT"]
    assert [c.amount_quote for c in b_pers.cashflows] == [
        pytest.approx(-5000.0),
        pytest.approx(-2500.0),
        pytest.approx(1150.0),
        pytest.approx(300.0),
    ]

    # Part B: Immutable `orig_start` ledger cursor even after fill pagination mutates `cur_start`
    orig_start_ms = 1_700_000_000_000
    ledger_req_starts: list[int] = []
    fill_page = {"count": 0}

    def _fake_hl_post(payload: dict[str, Any], **_kwargs: Any) -> Any:
        ptype = payload.get("type")
        if ptype == "userFillsByTime":
            fill_page["count"] += 1
            if fill_page["count"] == 1:
                # Return 2,000 fills advancing max_t by 30 days so cur_start mutates!
                return [
                    {
                        "coin": "BTC",
                        "px": "100000",
                        "sz": "0.01",
                        "side": "B",
                        "time": orig_start_ms + i * 1_296_000,
                        "startPosition": "0",
                        "closedPnl": "0",
                        "fee": "0.1",
                        "tid": i + 1,
                        "hash": f"0x{i}",
                    }
                    for i in range(2000)
                ]
            return []
        if ptype == "userNonFundingLedgerUpdates":
            ledger_req_starts.append(int(payload["startTime"]))
            return []
        if ptype == "userFunding":
            return []
        return {}

    monkeypatch.setattr(hl_mod, "_hl_post", _fake_hl_post)
    hl_mod.fetch_hyperliquid_wallet(
        vault_addr, tmp_path / "hl_fetch", start_time_ms=orig_start_ms, max_fills=5000, sleep_sec=0.0
    )
    assert len(ledger_req_starts) >= 1
    expected_l_start = max(0, orig_start_ms - 180 * 86400 * 1000)
    assert ledger_req_starts[0] == expected_l_start  # immutable orig_start, NOT mutated cur_start!

    # Part C: HL 5,000-candle cap warning + paginated HL funding truncated <= cutoff_ts_ms
    w0 = 1_700_000_000_000
    w1 = w0 + 6000 * 3_600_000  # 6,000 hours requested (> 5,000 HL cap)
    cutoff_ms = w0 + 5_500 * 3_600_000
    hl_bundle = LedgerBundle(
        name="hl_test",
        venue="hyperliquid",
        account_id=vault_addr,
        source_path=str(v_dir),
        source_sha256="abc",
        fills=[],
        positions=[_make_pos("rt1", "hyperliquid", vault_addr, "BTCUSDT", "BTC", w0, w1, 100.0, 105.0, 4.9)],
    )

    def _fake_hl_candles(raw_coin: str, tf: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        # Simulate Hyperliquid 5,000-candle server cap returning only the last 5,000 hours!
        truncated_start = end_ms - 5000 * 3_600_000
        return _make_ohlcv_df(truncated_start, 5000, bar_ms=3_600_000)

    def _fake_hl_funding(raw_coin: str, start_ms: int, end_ms: int, sleep_sec: float = 0.0) -> pd.DataFrame:
        # Include one settlement beyond cutoff_ms to test strict truncation
        return pd.DataFrame(
            {
                "funding_time_ms": [
                    cutoff_ms - 7_200_000,
                    cutoff_ms - 3_600_000,
                    cutoff_ms + 3_600_000,  # MUST be dropped!
                ],
                "funding_rate": [0.0001, 0.0002, 0.9999],
            }
        )

    monkeypatch.setattr(mkt_mod, "_fetch_hyperliquid_candles", _fake_hl_candles)
    monkeypatch.setattr(mkt_mod, "_fetch_hyperliquid_funding", _fake_hl_funding)

    mkt_out = tmp_path / "hl_mkt"
    res = mkt_mod.fetch_market_data_for_bundle(
        hl_bundle,
        mkt_out,
        tf="1h",
        benchmark=None,
        include_funding=True,
        cutoff_utc=cutoff_ms,
        sleep_sec=0.0,
    )
    assert "HYPERLIQUID_5000_CANDLE_CAP_TRUNCATED" in res["warnings"]
    manifest = json.loads((mkt_out / "universe_manifest.json").read_text(encoding="utf-8"))
    assert "HYPERLIQUID_5000_CANDLE_CAP_TRUNCATED" in manifest["warnings"]
    assert manifest["symbols"]["BTCUSDT"]["hl_candle_cap_truncated"] is True

    f_saved = pd.read_csv(mkt_out / "funding" / "BTCUSDT_funding.csv.gz")
    assert len(f_saved) == 2
    assert int(f_saved["funding_time_ms"].max()) <= cutoff_ms


# ---------------------------------------------------------------------------
# M-03: `1d` Execution Timeframe, Funding-Sum Preservation & Zero Double-Count
# ---------------------------------------------------------------------------


def test_m03_1d_exec_tf_funding_sum_and_zero_double_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day0_ms = 1_735_689_600_000  # 2025-01-01T00:00:00Z (exact UTC midnight)

    # Part A: `resample_ohlcv_causal` preserves `funding_rate` as SUM and drops incomplete trailing day
    df_1h = _make_ohlcv_df(day0_ms, 77, bar_ms=3_600_000, funding_rate=0.0001)  # 3 full days + 5 trailing hours
    df_1d = mkt_mod.resample_ohlcv_causal(df_1h, "1d")
    assert len(df_1d) == 3  # 4th incomplete day dropped!
    assert "funding_rate" in df_1d.columns
    for v in df_1d["funding_rate"].to_numpy(dtype=float):
        assert v == pytest.approx(0.0024)

    # Part B: `fetch_market_data_for_bundle` sums all 3x 8h Binance settlements inside a 1d bar (NOT .last()!)
    b_daily = LedgerBundle(
        name="bin_1d",
        venue="binance_copy",
        account_id="acc1",
        source_path=str(tmp_path),
        source_sha256="xyz",
        positions=[_make_pos("r1", "binance_copy", "acc1", "BTCUSDT", "BTCUSDT", day0_ms, day0_ms + 3 * 86_400_000)],
    )

    def _fake_bin_klines(sym: str, tf: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame:
        return _make_ohlcv_df(day0_ms, 5, bar_ms=86_400_000)

    def _fake_bin_funding(sym: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "funding_time_ms": [
                    day0_ms,
                    day0_ms + 8 * 3_600_000,
                    day0_ms + 16 * 3_600_000,
                ],
                "funding_rate": [0.0001, 0.0002, 0.0003],
            }
        )

    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_klines_rest", _fake_bin_klines)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_funding_rest", _fake_bin_funding)

    m_dir = tmp_path / "mkt_1d"
    mkt_mod.fetch_market_data_for_bundle(
        b_daily, m_dir, tf="1d", benchmark=None, include_funding=True, sleep_sec=0.0
    )
    saved_1d = pd.read_csv(m_dir / "BTCUSDT.csv.gz")
    row0 = saved_1d[saved_1d["ts_ms"] == day0_ms].iloc[0]
    assert float(row0["funding_rate"]) == pytest.approx(0.0006)  # 0.0001 + 0.0002 + 0.0003, NOT 0.0003!

    # Part C: CLI `--exec-tf 1d` executes cleanly AND zero double-counting when BOTH funding_map and inline funding_rate exist
    n_days = 70
    df_d_inline = _make_ohlcv_df(day0_ms, n_days, bar_ms=86_400_000, drift_per_bar=0.006, wave_amp=0.02, funding_rate=0.001)
    df_d_clean = df_d_inline.drop(columns=["funding_rate"])
    f_map_df = pd.DataFrame({"funding_time_ms": df_d_inline["ts_ms"], "funding_rate": 0.001})

    # 1. asymmetric_cta zero double-count
    r_cta_both = run_asymmetric_cta_kernel(
        {"BTCUSDT": df_d_inline},
        params={"directions": ["LONG"], "entry_lookback": 5},
        funding_map={"BTCUSDT": f_map_df},
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    r_cta_map = run_asymmetric_cta_kernel(
        {"BTCUSDT": df_d_clean},
        params={"directions": ["LONG"], "entry_lookback": 5},
        funding_map={"BTCUSDT": f_map_df},
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert r_cta_both["headline"]["trades_count"] > 0
    assert r_cta_both["headline"]["funding_pnl_pct"] != 0.0
    assert r_cta_both["headline"]["funding_pnl_pct"] == pytest.approx(r_cta_map["headline"]["funding_pnl_pct"])

    # 2. passive_wick_ladder zero double-count
    r_pwl_both = run_passive_wick_ladder_kernel(
        {"BTCUSDT": df_d_inline},
        params={"directions": ["LONG"], "near_offset_pct": 0.3, "tp_pct": 1.5, "price_stop_pct": 15.0},
        funding_map={"BTCUSDT": f_map_df},
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    r_pwl_map = run_passive_wick_ladder_kernel(
        {"BTCUSDT": df_d_clean},
        params={"directions": ["LONG"], "near_offset_pct": 0.3, "tp_pct": 1.5, "price_stop_pct": 15.0},
        funding_map={"BTCUSDT": f_map_df},
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert r_pwl_both["headline"]["trades_count"] > 0
    assert r_pwl_both["headline"]["funding_pnl_pct"] == pytest.approx(r_pwl_map["headline"]["funding_pnl_pct"])

    # 3. cross_sectional zero double-count
    xs_inline = {
        f"SYM{i}USDT": _make_ohlcv_df(day0_ms, 50, bar_ms=86_400_000, drift_per_bar=0.002 * (i + 1), funding_rate=0.001)
        for i in range(4)
    }
    xs_clean = {k: v.drop(columns=["funding_rate"]) for k, v in xs_inline.items()}
    xs_fmap = {k: pd.DataFrame({"funding_time_ms": v["ts_ms"], "funding_rate": 0.001}) for k, v in xs_inline.items()}
    r_xs_both = run_cross_sectional_kernel(
        xs_inline,
        params={"factor": "ret_7d", "top_k_long": 2, "min_history_bars": 10},
        funding_map=xs_fmap,
        mode="long_only",
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    r_xs_map = run_cross_sectional_kernel(
        xs_clean,
        params={"factor": "ret_7d", "top_k_long": 2, "min_history_bars": 10},
        funding_map=xs_fmap,
        mode="long_only",
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert r_xs_both["headline"]["funding_pnl_pct"] != 0.0
    assert r_xs_both["headline"]["funding_pnl_pct"] == pytest.approx(r_xs_map["headline"]["funding_pnl_pct"])

    # 4. CLI `replicate --exec-tf 1d`
    cli_mkt = tmp_path / "cli_mkt_1h"
    cli_mkt.mkdir()
    _make_ohlcv_df(day0_ms, 24 * 65, bar_ms=3_600_000, drift_per_bar=0.0005, funding_rate=0.0001).to_csv(
        cli_mkt / "BTCUSDT.csv.gz", index=False, compression="gzip"
    )
    spec_path = tmp_path / "spec_1d.json"
    spec_path.write_text(
        json.dumps(
            {
                "archetype": "trend_momentum_breakout",
                "hardened_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 8.0},
                "kernel_params": {"asymmetric_cta": {"donchian_bars": 5}},
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(["replicate", str(spec_path), "--market-dir", str(cli_mkt), "--exec-tf", "1d", "-o", str(tmp_path / "rep_1d")])
    assert rc == 0
    assert (tmp_path / "rep_1d" / "replication_report.json").exists()


# ---------------------------------------------------------------------------
# M-04: Read-Only Benchmark Enforcement with `universe_symbols`
# ---------------------------------------------------------------------------


def test_m04_readonly_benchmark_with_universe_symbols(tmp_path: Path) -> None:
    start_ms = 1_735_689_600_000
    mkt_dir = tmp_path / "mkt_m04"
    mkt_dir.mkdir()

    # BTCUSDT: massive volume -> automatically selected as causal `bench0`; steady uptrend so `bench0_dist_ema20 > 0`
    btc_df = _make_ohlcv_df(
        start_ms, 250, bar_ms=3_600_000, base_px=90_000.0, drift_per_bar=0.002, wave_amp=0.002, wick_pct=0.004, volume=500.0
    )
    # ALTUSDT: smaller volume -> tradable target only! Strong breakouts + 0.8% wicks so both CTA & wick ladder fire
    alt_df = _make_ohlcv_df(
        start_ms, 250, bar_ms=3_600_000, base_px=10.0, drift_per_bar=0.0045, wave_amp=0.05, wick_pct=0.008, volume=500.0
    )
    btc_df.to_csv(mkt_dir / "BTCUSDT.csv.gz", index=False, compression="gzip")
    alt_df.to_csv(mkt_dir / "ALTUSDT.csv.gz", index=False, compression="gzip")

    bench_filter = [{"feature": "bench0_dist_ema20", "op": ">=", "threshold": 0.0, "direction": "LONG"}]

    # 1. `asymmetric_cta` with `universe_symbols: ["ALTUSDT"]`
    spec_cta = tmp_path / "spec_cta.json"
    spec_cta.write_text(
        json.dumps(
            {
                "archetype": "trend_momentum_breakout",
                "universe_symbols": ["ALTUSDT"],
                "hardened_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 10.0},
                "kernel_params": {
                    "asymmetric_cta": {
                        "entry_lookback": 8,
                        "entry_filters": bench_filter,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_cta = run_replication(spec_cta, mkt_dir, out_dir=tmp_path / "rep_cta", exec_tf="1h")
    assert res_cta["report"]["headline"]["trades_count"] > 0
    assert {t["symbol"] for t in res_cta["sim_trades"]} == {"ALTUSDT"}  # ZERO trades on BTCUSDT!

    # 2. `passive_wick_ladder` with `universe_symbols: ["ALTUSDT"]`
    spec_pwl = tmp_path / "spec_pwl.json"
    spec_pwl.write_text(
        json.dumps(
            {
                "archetype": "passive_wick_ladder",
                "universe_symbols": ["ALTUSDT"],
                "hardened_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 12.0},
                "kernel_params": {
                    "passive_wick_ladder": {
                        "near_offset_pct": 0.4,
                        "tp_pct": 1.2,
                        "entry_filters": bench_filter,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_pwl = run_replication(spec_pwl, mkt_dir, out_dir=tmp_path / "rep_pwl", exec_tf="1h")
    assert res_pwl["report"]["headline"]["trades_count"] > 0
    assert {t["symbol"] for t in res_pwl["sim_trades"]} == {"ALTUSDT"}  # ZERO trades on BTCUSDT!

    # 3. `cross_sectional_rotational` must NOT be restricted by root `universe_symbols`
    xs_mkt = tmp_path / "mkt_xs_m04"
    xs_mkt.mkdir()
    for i, sym in enumerate(("BTCUSDT", "ALTUSDT", "SOLUSDT", "ETHUSDT", "DOGEUSDT")):
        _make_ohlcv_df(start_ms, 24 * 35, bar_ms=3_600_000, base_px=10.0 * (i + 1), drift_per_bar=0.0004 * (i + 1)).to_csv(
            xs_mkt / f"{sym}.csv.gz", index=False, compression="gzip"
        )
    spec_xs = tmp_path / "spec_xs.json"
    spec_xs.write_text(
        json.dumps(
            {
                "archetype": "cross_sectional_stat_arb",
                "universe_symbols": ["ALTUSDT"],
                "hardened_spec": {"enabled_directions": ["LONG"]},
                "kernel_params": {
                    "cross_sectional_rotational": {
                        "factor": "ret_7d",
                        "top_k_long": 3,
                        "min_history_bars": 24 * 10,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    res_xs = run_replication(spec_xs, xs_mkt, out_dir=tmp_path / "rep_xs", exec_tf="1h", mode="long_only")
    traded_xs_syms = {t["symbol"] for t in res_xs["sim_trades"]}
    assert len(traded_xs_syms) >= 2  # broad XS panel remained unrestricted!


# ---------------------------------------------------------------------------
# M-05: `universe_top_n` Freeze-to-Eval Integrity
# ---------------------------------------------------------------------------


def test_m05_universe_top_n_freeze_to_eval_integrity(tmp_path: Path) -> None:
    start_ms = 1_735_689_600_000
    pkg_dir = tmp_path / "pkg_m05"
    pkg_dir.mkdir()
    mkt_dir = tmp_path / "mkt_m05"
    mkt_dir.mkdir()

    for i, sym in enumerate(("BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT")):
        _make_ohlcv_df(start_ms, 24 * 30, bar_ms=3_600_000, base_px=50.0 + i * 10.0, drift_per_bar=0.0005).to_csv(
            mkt_dir / f"{sym}.csv.gz", index=False, compression="gzip"
        )

    spec_doc = {
        "archetype": "cross_sectional_stat_arb",
        "hardened_spec": {"enabled_directions": ["LONG"]},
        "kernel_params": {
            "cross_sectional_rotational": {
                "factor": "ret_7d",
                "top_k_long": 2,
                "min_history_bars": 24 * 8,
            }
        },
    }
    (pkg_dir / "strategy_spec.json").write_text(json.dumps(spec_doc, indent=2), encoding="utf-8")

    # 1. Freeze with explicit `--universe-top-n 30`
    rc_freeze = cli_main(
        [
            "lockbox",
            "freeze",
            str(pkg_dir),
            "--spec",
            str(pkg_dir / "strategy_spec.json"),
            "--universe-top-n",
            "30",
        ]
    )
    assert rc_freeze == 0
    lb_doc = json.loads((pkg_dir / "lockbox_freeze.json").read_text(encoding="utf-8"))
    assert lb_doc["universe_top_n"] == 30

    # 2. Conflicting CLI `--universe-top-n 80` under VIRGIN_LOCKBOX -> exit 2, ZERO files written!
    blocked_dir = tmp_path / "virgin_blocked"
    rc_conflict = cli_main(
        [
            "replicate",
            str(pkg_dir),
            "--market-dir",
            str(mkt_dir),
            "--eval-tag",
            "VIRGIN_LOCKBOX",
            "--universe-top-n",
            "80",
            "-o",
            str(blocked_dir),
        ]
    )
    assert rc_conflict == 2
    assert not blocked_dir.exists()

    # 3. Omitting `--universe-top-n` under VIRGIN_LOCKBOX auto-applies frozen `30`!
    ok_dir = tmp_path / "virgin_ok"
    rc_ok = cli_main(
        [
            "replicate",
            str(pkg_dir),
            "--market-dir",
            str(mkt_dir),
            "--eval-tag",
            "VIRGIN_LOCKBOX",
            "-o",
            str(ok_dir),
        ]
    )
    assert rc_ok == 0
    rep_doc = json.loads((ok_dir / "replication_report.json").read_text(encoding="utf-8"))
    assert rep_doc["universe_top_n"] == 30

    # 4. Auto-capture `universe_top_n` from `--replication-report` when CLI omits `--universe-top-n` on freeze
    pkg_auto = tmp_path / "pkg_m05_auto"
    pkg_auto.mkdir()
    (pkg_auto / "strategy_spec.json").write_text(json.dumps(spec_doc, indent=2), encoding="utf-8")
    (pkg_auto / "dev_rep.json").write_text(
        json.dumps(
            {
                "universe_top_n": 45,
                "headline": {"roi_pct": 12.5},
                "dsr": {"underpowered_track_record": False},
                "quarterly_stability": [{"roi_pct": 4.0}, {"roi_pct": 5.0}],
            }
        ),
        encoding="utf-8",
    )
    rc_auto = cli_main(
        [
            "lockbox",
            "freeze",
            str(pkg_auto),
            "--replication-report",
            str(pkg_auto / "dev_rep.json"),
        ]
    )
    assert rc_auto == 0
    lb_auto = json.loads((pkg_auto / "lockbox_freeze.json").read_text(encoding="utf-8"))
    assert lb_auto["universe_top_n"] == 45


# ---------------------------------------------------------------------------
# M-06: `BLACK + OBSERVABLE` Feasibility Copy Accuracy
# ---------------------------------------------------------------------------


def test_m06_black_observable_feasibility_copy() -> None:
    bundle = LedgerBundle(
        name="disc_obs",
        venue="binance_copy",
        account_id="acc_disc",
        source_path=".",
        source_sha256="deadbeef",
        positions=[
            _make_pos(
                f"rt_{i}",
                "binance_copy",
                "acc_disc",
                "BTCUSDT",
                "BTCUSDT",
                1_735_689_600_000 + i * 7_200_000,
                1_735_689_600_000 + i * 7_200_000 + 3_600_000,
                100.0,
                101.0,
                0.95,
            )
            for i in range(25)
        ],
        market_ohlcv={"BTCUSDT": _make_ohlcv_df(1_735_689_600_000, 100)},
    )

    # Case 1: BLACK + OBSERVABLE -> copy MUST reflect discretionary execution despite observable bar-level patterns!
    res_obs = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution": {"median_maker_ratio": 0.4}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness={"bot_score": 28, "verdict": "DISCRETIONARY_NO_BOT_FINGERPRINT"},
        obs={"verdict": "OBSERVABLE", "best_roc_auc": 0.78, "warnings": []},
        universe_audit={"warnings": []},
    )
    assert res_obs["tier"] == "REJECTED_DISCRETIONARY"
    assert res_obs["traffic_light"] == "BLACK"
    assert res_obs["requires_user_confirmation"] is True
    infra_txt = res_obs["barriers"][0]["infra_requirement"].lower()
    next_txt = res_obs["recommended_next_action"].lower()
    assert "discretionary" in infra_txt and "observable" in infra_txt
    assert "discretionary" in next_txt and "observable" in next_txt
    assert "no systematic bar-level signal detected" not in infra_txt
    assert "lacks observable causal signal" not in next_txt

    # Case 2: Contrast — BLACK + UNOBSERVABLE still uses the unobservable signal copy
    res_unobs = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution": {"median_maker_ratio": 0.4}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness={"bot_score": 22, "verdict": "DISCRETIONARY_NO_BOT_FINGERPRINT"},
        obs={"verdict": "UNOBSERVABLE_DO_NOT_AUTOMATE", "best_roc_auc": 0.51, "warnings": []},
        universe_audit={"warnings": []},
    )
    assert res_unobs["tier"] == "REJECTED_DISCRETIONARY"
    assert "no systematic bar-level signal detected" in res_unobs["barriers"][0]["infra_requirement"].lower()
    assert "lacks observable causal signal" in res_unobs["recommended_next_action"].lower()


# ---------------------------------------------------------------------------
# v0.4.1 Surgical Fixes: Off-:00 Cron Bot, Sizing Alpha Guards, Coarse-TF Sub-Bar & 2-Symbol Ablation
# ---------------------------------------------------------------------------


def test_v041_off_hour_daily_cron_bot_vs_two_day_manual_burst() -> None:
    from rea_quant.forensics.botness import score_botness_and_archetype
    from rea_quant.forensics.execution import run_execution_forensics
    from rea_quant.schema import CanonicalFill

    day0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
    offset_014506 = (1 * 3600 + 45 * 60 + 6) * 1000  # 01:45:06 UTC (strictly off-:00!)

    # Case 1: Positive control — daily cron bot at 01:45:06 UTC across 35 distinct UTC days (only 12 positions, 35 logical orders)
    rng = np.random.default_rng(7)
    cron_fills: list[CanonicalFill] = []
    for d in range(35):
        ts = day0 + d * 86_400_000 + offset_014506 + int(rng.integers(-4000, 4000))
        qty = float(0.1 + 0.07 * (d % 7))  # irregular sizing so Axis D = 0
        cron_fills.append(
            CanonicalFill(
                canonical_fill_id=f"cf_{d}",
                venue="hyperliquid",
                account_id="cron_bot",
                asset_class="crypto_perp",
                raw_symbol="BTC",
                canonical_symbol="BTCUSDT",
                event_type="TRADE",
                side="BUY" if d % 2 == 0 else "SELL",
                order_type="MARKET",
                timestamp_ms=ts,
                qty=qty,
                price=100_000.0 + d * 50.0,
                notional_quote=qty * (100_000.0 + d * 50.0),
                quote_currency="USDC",
                fee_quote=1.0,
                fee_usd=1.0,
                liquidity_role="TAKER",
                native_order_id=f"oid_{d}",
            )
        )
    cron_pos = [
        _make_pos(
            f"cp_{i}",
            "hyperliquid",
            "cron_bot",
            "BTCUSDT",
            "BTC",
            day0 + i * 2 * 86_400_000 + offset_014506,
            day0 + (i * 2 + 1) * 86_400_000 + offset_014506,
            avg_entry=100.0 + i * 17.0,
            avg_exit=101.0 + i * 17.0,
            net_pnl=10.0 if i % 2 == 0 else -8.0,
        )
        for i in range(12)
    ]
    for idx, p in enumerate(cron_pos):
        p.peak_notional_usd = 1000.0 + idx * 777.0  # irregular notional CV -> Axis D = 0

    b_cron = LedgerBundle(
        name="cron_bot",
        venue="hyperliquid",
        account_id="cron_bot",
        source_path=".",
        source_sha256="cronsha",
        fills=cron_fills,
        positions=cron_pos,
    )
    f_cron = run_execution_forensics(b_cron)
    clk = f_cron["clock_regularity"]
    assert clk["logical_order_count"] == 35
    assert clk["logical_order_distinct_utc_days"] == 35
    assert clk["logical_order_rayleigh_R"] >= 0.85
    assert clk["logical_order_rayleigh_p"] < 1e-10
    bot_cron = score_botness_and_archetype(
        b_cron,
        f_cron,
        {"markout_table": []},
        {"entry_alpha": {}, "sizing_alpha": {}},
    )
    assert bot_cron["evidence_breakdown"]["clock_and_batch_timing"] == 32.0
    assert bot_cron["bot_score"] >= 32.0
    assert bot_cron["verdict"] == "LIKELY_SYSTEMATIC_OR_SEMI_AUTO"

    # Case 2: Negative control — 2-day manual burst (< 10 distinct UTC days) MUST stay BLACK (< 30)!
    burst_fills: list[CanonicalFill] = []
    for i in range(36):
        day_idx = i % 2  # ONLY 2 distinct UTC days!
        ts = day0 + day_idx * 86_400_000 + offset_014506 + i * 25_000
        qty = float(0.1 + 0.13 * (i % 9))
        burst_fills.append(
            CanonicalFill(
                canonical_fill_id=f"bf_{i}",
                venue="hyperliquid",
                account_id="manual_burst",
                asset_class="crypto_perp",
                raw_symbol="BTC",
                canonical_symbol="BTCUSDT",
                event_type="TRADE",
                side="BUY" if i % 2 == 0 else "SELL",
                order_type="MARKET",
                timestamp_ms=ts,
                qty=qty,
                price=100_000.0,
                notional_quote=qty * 100_000.0,
                quote_currency="USDC",
                fee_quote=1.0,
                fee_usd=1.0,
                liquidity_role="TAKER",
                native_order_id=f"boid_{i}",
            )
        )
    burst_pos = [
        _make_pos(
            f"bp_{i}",
            "hyperliquid",
            "manual_burst",
            "BTCUSDT",
            "BTC",
            day0 + (i % 2) * 86_400_000 + offset_014506 + i * 30_000,
            day0 + (i % 2) * 86_400_000 + offset_014506 + i * 30_000 + 600_000,
        )
        for i in range(18)
    ]
    for idx, p in enumerate(burst_pos):
        p.peak_notional_usd = 500.0 + (idx**2) * 95.0

    b_burst = LedgerBundle(
        name="manual_burst",
        venue="hyperliquid",
        account_id="manual_burst",
        source_path=".",
        source_sha256="burstsha",
        fills=burst_fills,
        positions=burst_pos,
    )
    f_burst = run_execution_forensics(b_burst)
    assert f_burst["clock_regularity"]["logical_order_distinct_utc_days"] == 2
    bot_burst = score_botness_and_archetype(
        b_burst,
        f_burst,
        {"markout_table": []},
        {"entry_alpha": {}, "sizing_alpha": {}},
    )
    assert bot_burst["evidence_breakdown"]["clock_and_batch_timing"] <= 22.0
    assert bot_burst["bot_score"] < 30.0
    assert bot_burst["verdict"] == "DISCRETIONARY_NO_BOT_FINGERPRINT"


def test_v041_sizing_alpha_credit_three_way_guards() -> None:
    from rea_quant.forensics.botness import score_botness_and_archetype

    def _run_case(closed_n: int, p_val: float, cov_delta_dec: float) -> float:
        bundle = LedgerBundle(
            name="sa_test",
            venue="binance_copy",
            account_id="sa",
            source_path=".",
            source_sha256="sa",
            positions=[],
        )
        forensics = {
            "headline": {
                "total_fills": 0,
                "logical_orders_count": 0,
                "closed_positions": closed_n,
                "carry_pnl_share": 0.0,
                "median_hold_sec": 3600.0,
                "profit_factor": 1.1,
                "daily_sharpe_ann": 0.5,
                "win_rate": 0.5,
                "payoff_ratio": 1.1,
                "win_median_hold_sec": 3600.0,
                "loss_median_hold_sec": 3600.0,
                "long_count": closed_n,
                "short_count": 0,
                "unique_symbols": 1,
                "net_pnl_usd": 1000.0,
            },
            "clock_regularity": {
                "sample_n": closed_n,
                "strongest_period": None,
                "boundary_lift": 1.0,
                "tied_order_ms_share": 0.0,
                "clock_score": 0.0,
            },
            "execution_modes": {
                "covered_positions": 0,
                "passive_limit_share": 0.0,
                "median_maker_ratio": None,
                "logical_orders_per_day": 0.0,
            },
            "ladder_and_ticks": {
                "testable_3plus_batches": 0,
                "lattice_conformity_ratio": 0.0,
                "front_run_10tick_total": 0,
                "front_run_10tick_rate": 0.0,
                "multi_rung_batches": 0,
            },
            "sizing_law": {
                "dominant_sizing_law": "unstructured",
                "discrete_tier_coverage": 0.0,
                "sample_n": closed_n,
                "notional_cv": 0.9,
            },
            "exit_slicing": {"positions_with_3plus_equal_market_clips": 0, "div10_twap_matches": 0},
            "sibling_sync": {"available": False},
            "concurrency_and_exposure": {"simultaneous_long_short_rate": 0.0, "peak_concurrent_positions": 1},
        }
        decomp = {
            "entry_alpha": {"evaluated_n": 0},
            "sizing_alpha": {
                "evaluated_n": closed_n,
                "size_permutation_p_value": p_val,
                "sizing_cov_delta": cov_delta_dec,
            },
        }
        out = score_botness_and_archetype(bundle, forensics, {"markout_table": []}, decomp)
        return float(out["evidence_breakdown"]["statistical_systematic_signal"])

    # Passes all 3 guards (n>=25, p<=0.02, spread>=+1.0pp) and strictly caps at <= 10.0
    pts_ok = _run_case(closed_n=30, p_val=0.01, cov_delta_dec=0.20)  # +20pp
    assert 6.0 <= pts_ok <= 10.0
    assert pts_ok == 10.0

    # Blocked if closed_positions < 25
    assert _run_case(closed_n=24, p_val=0.005, cov_delta_dec=0.15) == 0.0
    # Blocked if p > 0.02
    assert _run_case(closed_n=30, p_val=0.05, cov_delta_dec=0.15) == 0.0
    # Blocked if spread < +1.0pp or negative
    assert _run_case(closed_n=30, p_val=0.01, cov_delta_dec=0.005) == 0.0
    assert _run_case(closed_n=30, p_val=0.01, cov_delta_dec=-0.05) == 0.0


def test_v041_coarse_bar_sub_bar_hold_vs_true_microstructure() -> None:
    from rea_quant.reverse.observability import run_observability_ceiling

    t0 = 1_735_689_600_000
    df_1h = _make_ohlcv_df(t0, 600, bar_ms=3_600_000, base_px=100.0, drift_per_bar=0.0002, wave_amp=0.01)

    # Case 1: Coarse 1h bars (`> 300s`), median_hold = 8h, pct_hold_lt_60s = 0%, pct_hold_lt_1bar = 16.7% (5/30 held 30m)
    pos_coarse: list[CanonicalPosition] = []
    for i in range(30):
        open_ms = int(df_1h["ts_ms"].iloc[40 + i * 15])
        hold_ms = 1_800_000 if i < 5 else 8 * 3_600_000  # 5 trades = 30m (<1h bar), 25 trades = 8h
        p = _make_pos(f"c_{i}", "okx_copy", "acc", "BTCUSDT", "BTC-USDT-SWAP", open_ms, open_ms + hold_ms)
        p.return_pct_unlev = 0.015 if i % 2 == 0 else -0.012
        p.net_pnl_quote = 15.0 if i % 2 == 0 else -12.0
        pos_coarse.append(p)

    b_coarse = LedgerBundle(
        name="coarse_1h",
        venue="okx_copy",
        account_id="acc",
        source_path=".",
        source_sha256="csha",
        positions=pos_coarse,
        market_ohlcv={"BTCUSDT": df_1h},
    )
    obs_coarse = run_observability_ceiling(b_coarse)
    assert "COARSE_BAR_SUB_BAR_HOLD" in obs_coarse["warnings"]
    assert "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" not in obs_coarse["warnings"]
    assert obs_coarse["microstructure_spread_capture_unreplicable"] is False

    # Case 2: True sub-minute holds (`pct_hold_lt_60s = 20% >= 10%`) on 1h bars STILL triggers microstructure gate!
    pos_submin: list[CanonicalPosition] = []
    for i in range(30):
        open_ms = int(df_1h["ts_ms"].iloc[40 + i * 15])
        hold_ms = 25_000 if i < 6 else 8 * 3_600_000  # 6/30 = 20% held 25s (<60s)!
        p = _make_pos(f"s_{i}", "okx_copy", "acc", "BTCUSDT", "BTC-USDT-SWAP", open_ms, open_ms + hold_ms)
        p.return_pct_unlev = 0.01
        pos_submin.append(p)

    b_submin = LedgerBundle(
        name="submin_1h",
        venue="okx_copy",
        account_id="acc",
        source_path=".",
        source_sha256="ssha",
        positions=pos_submin,
        market_ohlcv={"BTCUSDT": df_1h},
    )
    obs_submin = run_observability_ceiling(b_submin)
    assert obs_submin["microstructure_spread_capture_unreplicable"] is True
    assert "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE" in obs_submin["warnings"]

    # Case 3: `INSUFFICIENT_OBSERVABLE_SAMPLES` distinguishes purged-CV fold collapse from `< 8` entries!
    pos_long_hold: list[CanonicalPosition] = []
    # Span active window [bar 60, bar 460] with >= 100 flat bars, while 9 entries cluster tightly under 120h purge!
    lh_bars = [60] + [240 + i * 2 for i in range(9)]
    for i, b_idx in enumerate(lh_bars):
        open_ms = int(df_1h["ts_ms"].iloc[b_idx])
        hold_ms = 120 * 3_600_000  # 5-day hold -> long hold-time purge leaves too few valid OOF folds!
        pos_long_hold.append(_make_pos(f"lh_{i}", "hyperliquid", "acc", "BTCUSDT", "BTC", open_ms, open_ms + hold_ms))
    b_lh = LedgerBundle(
        name="long_hold_purge",
        venue="hyperliquid",
        account_id="acc",
        source_path=".",
        source_sha256="lhsha",
        positions=pos_long_hold,
        market_ohlcv={"BTCUSDT": df_1h},
    )
    obs_lh = run_observability_ceiling(b_lh)
    assert obs_lh["verdict"] == "INSUFFICIENT_OBSERVABLE_SAMPLES"
    assert obs_lh["long"]["status"] == "INSUFFICIENT_OOF_FOLDS"
    assert "purged-cv oof folds" in obs_lh["reason"].lower()
    assert "fewer than 8" not in obs_lh["reason"].lower()


def test_v041_two_symbol_imbalanced_book_symbol_fingerprint_ablation() -> None:
    from rea_quant.reverse.observability import run_observability_ceiling

    rng = np.random.default_rng(123)
    t0 = 1_735_689_600_000
    n = 1200

    # Two symbols with drastically different baseline volatility & liquidity levels
    ts = np.arange(n, dtype=np.int64) * 3_600_000 + t0
    r_low = rng.normal(0.0, 0.002, size=n)
    c_low = 50_000.0 * np.exp(np.cumsum(r_low))
    df_low = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": np.concatenate([[c_low[0]], c_low[:-1]]),
            "high": c_low * 1.003,
            "low": c_low * 0.997,
            "close": c_low,
            "volume": np.full(n, 2000.0),
            "quote_volume": np.full(n, 2000.0) * c_low,
        }
    )
    df_low.attrs["bar_interval_sec"] = 3600.0

    r_hi = rng.normal(0.0, 0.035, size=n)
    c_hi = 25.0 * np.exp(np.cumsum(r_hi))
    df_hi = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": np.concatenate([[c_hi[0]], c_hi[:-1]]),
            "high": c_hi * 1.045,
            "low": c_hi * 0.955,
            "close": c_hi,
            "volume": np.full(n, 1000.0),
            "quote_volume": np.full(n, 1000.0) * c_hi,
        }
    )
    df_hi.attrs["bar_interval_sec"] = 3600.0

    # Severely imbalanced 2-symbol book: 45 completely random entries on LOWVOLUSDT vs 4 on HIGHVOLUSDT!
    low_bars = sorted(rng.choice(np.arange(260, n - 20), size=45, replace=False))
    hi_bars = sorted(rng.choice(np.arange(260, n - 20), size=4, replace=False))
    positions: list[CanonicalPosition] = []
    for k, b in enumerate(low_bars):
        positions.append(_make_pos(f"l_{k}", "okx_copy", "imb", "LOWVOLUSDT", "LOWVOL-USDT-SWAP", int(ts[b]), int(ts[b + 2])))
    for k, b in enumerate(hi_bars):
        positions.append(_make_pos(f"h_{k}", "okx_copy", "imb", "HIGHVOLUSDT", "HIGHVOL-USDT-SWAP", int(ts[b]), int(ts[b + 2])))

    bundle = LedgerBundle(
        name="two_sym_imb",
        venue="okx_copy",
        account_id="imb",
        source_path=".",
        source_sha256="imbsha",
        positions=positions,
        market_ohlcv={"LOWVOLUSDT": df_low, "HIGHVOLUSDT": df_hi},
    )
    obs = run_observability_ceiling(bundle)
    lr = obs["long"]
    assert lr["status"] == "OK"
    # v0.4.1 lowered guard from >=3 to >=2 symbols -> MUST populate symbol_fingerprint_free_roc_auc!
    assert lr["symbol_fingerprint_free_roc_auc"] is not None
    # Raw cross-symbol vol/liq leaks high mean_fold_roc_auc (~0.75+), while fingerprint-free collapses to ~0.50!
    assert lr["mean_fold_roc_auc"] - lr["symbol_fingerprint_free_roc_auc"] > 0.08
    assert "CONFOUNDED_BY_ACTIVITY_OR_SYMBOL_BASE_RATE" in obs["warnings"]
    assert obs["verdict"] != "OBSERVABLE"


# ---------------------------------------------------------------------------
# v0.4.2 Fixes: Causal Liquidity Ranking & Top-N/Age, Warmup CV Window,
# Coarse-Bar YELLOW Barrier, UI-Clicker Mechanical Cap & Pre-Era Tail Risk
# ---------------------------------------------------------------------------


def test_v042_cta_and_pwl_liquidity_ranking_shift1_and_causal_universe(tmp_path: Path) -> None:
    day_ms = 86_400_000
    t0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
    n = 45
    ts = t0 + np.arange(n, dtype=np.int64) * day_ms

    def _make_breakout_and_wick_df(start_bar: int, qv_per_bar: float) -> pd.DataFrame:
        k = n - start_bar
        t_sub = ts[start_bar:]
        trig_local = 32 - start_bar  # global bar 32 is the simultaneous entry bar
        o = np.full(k, 100.0)
        h = np.full(k, 100.4)
        l = np.full(k, 99.6)
        c = np.full(k, 100.0)
        # Bar 31: breakout close=108 -> Donchian LONG triggers at open[32]
        o[trig_local - 1], h[trig_local - 1], l[trig_local - 1], c[trig_local - 1] = 100.0, 108.5, 100.0, 108.0
        # Bar 32: open=108, dip low=105 (-2.8%) so passive_wick_ladder fills too, then rally
        o[trig_local], h[trig_local], l[trig_local], c[trig_local] = 108.0, 111.0, 105.0, 110.5
        for bi in range(trig_local + 1, k):
            px = 110.5 + (bi - trig_local) * 0.8
            o[bi], h[bi], l[bi], c[bi] = px, px + 1.0, px - 0.5, px + 0.5
        df = pd.DataFrame(
            {
                "ts_ms": t_sub,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": np.full(k, qv_per_bar / 100.0),
                "quote_volume": np.full(k, qv_per_bar),
            }
        )
        df.attrs["bar_interval_sec"] = 86_400.0
        return df

    # AAAUSDT comes FIRST alphabetically, but has 1,000x LOWER lagged 24h dollar volume than ZZZUSDT!
    df_aaa = _make_breakout_and_wick_df(0, qv_per_bar=10_000.0)
    df_zzz = _make_breakout_and_wick_df(0, qv_per_bar=10_000_000.0)
    # NEWUSDT listed only 5 days before bar 32 (start_bar=27) with massive volume $50M/bar
    df_new = _make_breakout_and_wick_df(27, qv_per_bar=50_000_000.0)

    # 1. Alphabetical-bias defeat (`max_concurrent_positions=1` -> ZZZUSDT MUST beat AAAUSDT!)
    cta_p = {"entry_lookback": 10, "directions": ["LONG"], "max_concurrent_positions": 1, "init_sl_atr": 4.0}
    pwl_p = {"directions": ["LONG"], "max_concurrent_positions": 1, "near_offset_pct": 1.0, "tp_pct": 2.0, "price_stop_pct": 12.0}

    r_cta = run_asymmetric_cta_kernel({"AAAUSDT": df_aaa, "ZZZUSDT": df_zzz}, params=cta_p, since_ms=int(ts[32]))
    r_pwl = run_passive_wick_ladder_kernel({"AAAUSDT": df_aaa, "ZZZUSDT": df_zzz}, params=pwl_p, since_ms=int(ts[32]))
    assert r_cta["sim_trades"] and r_cta["sim_trades"][0]["symbol"] == "ZZZUSDT"
    assert r_pwl["sim_trades"] and r_pwl["sim_trades"][0]["symbol"] == "ZZZUSDT"

    # 2. Strict `shift(1)` bar-t volume mutation canary:
    # Blow up AAAUSDT's bar-32 volume to $1e15 (1e8x larger than ZZZUSDT) while keeping <= bar 31 untouched ->
    # BOTH kernels MUST STILL pick ZZZUSDT on bar 32 (zero bar-t volume leakage!).
    df_aaa_mut = df_aaa.copy()
    df_aaa_mut.loc[32, "quote_volume"] = 1e15
    df_aaa_mut.loc[32, "volume"] = 1e13
    r_cta_mut = run_asymmetric_cta_kernel({"AAAUSDT": df_aaa_mut, "ZZZUSDT": df_zzz}, params=cta_p, since_ms=int(ts[32]))
    r_pwl_mut = run_passive_wick_ladder_kernel({"AAAUSDT": df_aaa_mut, "ZZZUSDT": df_zzz}, params=pwl_p, since_ms=int(ts[32]))
    assert r_cta_mut["sim_trades"][0]["symbol"] == "ZZZUSDT"
    assert r_pwl_mut["sim_trades"][0]["symbol"] == "ZZZUSDT"

    # 3. Causal `min_listing_age_days=10` masked BEFORE `universe_top_n=1`:
    # NEWUSDT (age=5d < 10d, vol=$50M) is masked out BEFORE Top-1, so ZZZUSDT ($10M) wins Top-1 and AAAUSDT ($10k) is excluded!
    cta_top1 = {"entry_lookback": 3, "directions": ["LONG"], "max_concurrent_positions": 5, "init_sl_atr": 4.0}
    pwl_top1 = {"directions": ["LONG"], "max_concurrent_positions": 5, "near_offset_pct": 1.0, "tp_pct": 2.0, "price_stop_pct": 12.0}
    panel3 = {"AAAUSDT": df_aaa, "ZZZUSDT": df_zzz, "NEWUSDT": df_new}

    r_cta_u = run_asymmetric_cta_kernel(
        panel3, params=cta_top1, since_ms=int(ts[32]), until_ms=int(ts[35]), universe_top_n=1, min_listing_age_days=10
    )
    r_pwl_u = run_passive_wick_ladder_kernel(
        panel3, params=pwl_top1, since_ms=int(ts[32]), until_ms=int(ts[35]), universe_top_n=1, min_listing_age_days=10
    )
    assert {t["symbol"] for t in r_cta_u["sim_trades"]} == {"ZZZUSDT"}
    assert {t["symbol"] for t in r_pwl_u["sim_trades"]} == {"ZZZUSDT"}

    # 4. Default safety in `run_replication`: omitting `--universe-top-n` leaves `universe_top_n=None` for CTA/PWL!
    mkt_dir = tmp_path / "mkt_v042"
    mkt_dir.mkdir()
    df_aaa.to_csv(mkt_dir / "AAAUSDT.csv.gz", index=False, compression="gzip")
    df_zzz.to_csv(mkt_dir / "ZZZUSDT.csv.gz", index=False, compression="gzip")
    spec_path = tmp_path / "spec_cta_v042.json"
    spec_path.write_text(
        json.dumps(
            {
                "archetype": "trend_momentum_breakout",
                "hardened_spec": {"enabled_directions": ["LONG"], "max_concurrent_positions": 5},
                "kernel_params": {"asymmetric_cta": {"entry_lookback": 10, "init_sl_atr": 4.0}},
            }
        ),
        encoding="utf-8",
    )
    rep_def = run_replication(spec_path, mkt_dir, out_dir=tmp_path / "rep_def", exec_tf="1d", since=int(ts[32]))
    assert rep_def["report"]["universe_top_n"] is None  # did NOT forward XS default 80!
    assert {t["symbol"] for t in rep_def["sim_trades"]} == {"AAAUSDT", "ZZZUSDT"}

    rep_top1 = run_replication(
        spec_path, mkt_dir, out_dir=tmp_path / "rep_top1", exec_tf="1d", since=int(ts[32]), universe_top_n=1
    )
    assert rep_top1["report"]["universe_top_n"] == 1
    assert {t["symbol"] for t in rep_top1["sim_trades"]} == {"ZZZUSDT"}


def test_v042_observability_warmup_window_preserves_cv_folds_under_since() -> None:
    from rea_quant.ingest import slice_ledger_bundle
    from rea_quant.reverse.observability import run_observability_ceiling

    rng = np.random.default_rng(99)
    t0 = 1_735_689_600_000
    n_total = 2400  # 100 days of 1h bars: 80 days pre-since warmup + 20 days active era!
    bar_ms = 3_600_000
    ts = t0 + np.arange(n_total, dtype=np.int64) * bar_ms

    rets = rng.normal(0.0, 0.004, size=n_total)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = np.concatenate([[100.0], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.003
    lows = np.minimum(opens, closes) * 0.997

    # Plant 40 genuine dip-entry signals strictly in the final 20 days (bars 1930..2380)
    since_idx = 1920
    since_ms = int(ts[since_idx])
    until_ms = int(ts[n_total - 5])
    entry_bars = list(range(1930, 2370, 11))[:40]
    for b in entry_bars:
        # Sharp completed bar dip at b-1 -> causal dist_ema20_atr / zscore_20 / ret_1 signal at bar b!
        closes[b - 1] = opens[b - 1] * 0.94
        lows[b - 1] = closes[b - 1] * 0.99
        opens[b] = closes[b - 1]

    df = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n_total, 1000.0),
            "quote_volume": np.full(n_total, 1000.0) * closes,
        }
    )
    df.attrs["bar_interval_sec"] = 3600.0

    # Include pre-since noise positions that will be sliced away, plus the 40 active post-since positions
    positions = [
        _make_pos(f"pre_{k}", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", int(ts[200 + k * 20]), int(ts[202 + k * 20]))
        for k in range(10)
    ] + [
        _make_pos(f"act_{k}", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", int(ts[b]), int(ts[b + 1]))
        for k, b in enumerate(entry_bars)
    ]
    bundle = LedgerBundle(
        name="warmup_cv",
        venue="binance_copy",
        account_id="acc",
        source_path=".",
        source_sha256="wsha",
        positions=positions,
        market_ohlcv={"BTCUSDT": df},
    )
    slice_ledger_bundle(bundle, since_ms=since_ms, until_ms=until_ms)
    bundle.metadata["era_slice"] = {"effective_since_ms": since_ms, "effective_until_ms": until_ms, "applied": True}

    # Pre-since warmup bars remain in market_ohlcv, yet CV evaluates ONLY inside active window [w0, w1]!
    assert len(bundle.market_ohlcv["BTCUSDT"]) > 2300
    obs = run_observability_ceiling(bundle)
    lr = obs["long"]
    assert lr["status"] == "OK"
    assert lr["valid_folds"] >= 4  # would collapse if 80d warmup diluted the 5 folds!
    assert lr["sample_total"] <= 500  # pre-since y==0 warmup bars excluded from CV!
    assert lr["effective_roc_auc"] >= 0.70  # full rolling features had zero warmup NaN loss!


def test_v042_feasibility_coarse_bar_resolution_mismatch_vs_subminute_red() -> None:
    t0 = 1_735_689_600_000
    # Case A: Systematic bot on coarse 1h bars with 2h median hold and 0% <60s holds -> YELLOW COARSE_BAR_RESOLUTION_MISMATCH (NO aggTrades!)
    pos_coarse = [
        _make_pos(
            f"cb_{i}",
            "binance_copy",
            "acc",
            "BTCUSDT",
            "BTCUSDT",
            t0 + i * 10_800_000,
            t0 + i * 10_800_000 + (1_800_000 if i < 4 else 7_200_000),
        )
        for i in range(25)
    ]
    b_coarse = LedgerBundle(
        name="coarse_bot",
        venue="binance_copy",
        account_id="acc",
        source_path=".",
        source_sha256="cbsha",
        positions=pos_coarse,
        market_ohlcv={"BTCUSDT": _make_ohlcv_df(t0, 200, bar_ms=3_600_000)},
    )
    feas_coarse = compute_feasibility_and_barriers(
        bundle=b_coarse,
        forensics={"execution": {"median_maker_ratio": 0.4}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness={"bot_score": 60.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "trend_momentum_breakout"},
        obs={
            "verdict": "OBSERVABLE",
            "microstructure_spread_capture_unreplicable": False,
            "sub_bar_blind_spot": {
                "triggered": False,
                "coarse_bar_sub_bar_hold": True,
                "bar_interval_sec": 3600.0,
                "sub_bar_hold_share": 0.16,
                "median_hold_sec": 7200.0,
                "pct_hold_lt_60s": 0.0,
            },
            "warnings": ["COARSE_BAR_SUB_BAR_HOLD"],
        },
        universe_audit={"warnings": []},
    )
    assert feas_coarse["traffic_light"] == "YELLOW"
    assert feas_coarse["tier"] == "MEDIUM_NEEDS_TICK_DATA"
    assert feas_coarse["requires_user_confirmation"] is True
    assert "COARSE_BAR_RESOLUTION_MISMATCH" in feas_coarse["barrier_codes"]
    assert "SUB_MINUTE_LATENCY_BARRIER" not in feas_coarse["barrier_codes"]
    cb_barrier = next(b for b in feas_coarse["barriers"] if b["code"] == "COARSE_BAR_RESOLUTION_MISMATCH")
    assert "--tf 5m" in cb_barrier["free_data_option"]
    assert "aggtrades" not in cb_barrier["free_data_option"].lower()

    # Case B: True sub-minute maker scalper (`pct_hold_lt_60s=55%`, `maker_share=92%`) -> RED preserved!
    pos_hft = [
        _make_pos(f"hf_{i}", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", t0 + i * 300_000, t0 + i * 300_000 + 20_000)
        for i in range(25)
    ]
    b_hft = LedgerBundle(
        name="hft_scalper",
        venue="binance_copy",
        account_id="acc",
        source_path=".",
        source_sha256="hfsha",
        positions=pos_hft,
        market_ohlcv={"BTCUSDT": _make_ohlcv_df(t0, 200, bar_ms=60_000)},
    )
    feas_hft = compute_feasibility_and_barriers(
        bundle=b_hft,
        forensics={"execution": {"median_maker_ratio": 0.92}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness={"bot_score": 70.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "passive_wick_ladder"},
        obs={
            "verdict": "OBSERVABLE_ENTRY_SUB_BAR_EXECUTION",
            "microstructure_spread_capture_unreplicable": True,
            "sub_bar_blind_spot": {"triggered": True, "coarse_bar_sub_bar_hold": False},
            "warnings": ["SUB_BAR_EXECUTION_BLIND_SPOT", "MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE"],
        },
        universe_audit={"warnings": []},
    )
    assert feas_hft["traffic_light"] == "RED"
    assert feas_hft["tier"] == "HIGH_INSTITUTIONAL_BARRIER"
    assert "L2_QUEUE_PRIORITY_MAKER_BARRIER" in feas_hft["barrier_codes"]


def test_v042_botness_ui_terminal_mechanical_cap_vs_cron_bot() -> None:
    from rea_quant.forensics.botness import score_botness_and_archetype

    t0 = 1_735_689_600_000
    bundle = LedgerBundle(
        name="ui_clicker",
        venue="binance_copy",
        account_id="ui",
        source_path=".",
        source_sha256="uisha",
        positions=[_make_pos(f"u_{i}", "binance_copy", "ui", "BTCUSDT", "BTCUSDT", t0 + i * 7_200_000, t0 + i * 7_200_000 + 3_600_000) for i in range(45)],
        market_ohlcv={"BTCUSDT": _make_ohlcv_df(t0, 120)},
    )
    # All 5 mechanical axes == 0.0, no apiKeyTag, yet deterministic_sizing_law=20 + statistical_systematic_signal=15 (= 35 raw!)
    forensics_ui = {
        "headline": {
            "total_fills": 0,
            "logical_orders_count": 0,
            "closed_positions": 45,
            "carry_pnl_share": 0.0,
            "median_hold_sec": 3600.0,
            "profit_factor": 1.8,
            "daily_sharpe_ann": 2.0,
            "win_rate": 0.55,
            "payoff_ratio": 1.5,
            "win_median_hold_sec": 4000.0,
            "loss_median_hold_sec": 3000.0,
            "long_count": 45,
            "short_count": 0,
            "unique_symbols": 1,
            "net_pnl_usd": 5000.0,
        },
        "clock_regularity": {
            "sample_n": 45,
            "strongest_period": None,
            "boundary_lift": 1.0,
            "tied_order_ms_share": 0.0,
            "clock_score": 0.0,
        },
        "execution_modes": {
            "covered_positions": 0,
            "passive_limit_share": 0.0,
            "median_maker_ratio": None,
            "logical_orders_per_day": 0.0,
        },
        "ladder_and_ticks": {
            "testable_3plus_batches": 0,
            "lattice_conformity_ratio": 0.0,
            "front_run_10tick_total": 0,
            "front_run_10tick_rate": 0.0,
            "multi_rung_batches": 0,
        },
        "sizing_law": {
            "dominant_sizing_law": "discrete_notional_tiers",
            "discrete_tier_coverage": 1.0,  # 20.0 pts from clicking fixed UI buttons!
            "sample_n": 45,
            "notional_cv": 0.1,
        },
        "exit_slicing": {"positions_with_3plus_equal_market_clips": 0, "div10_twap_matches": 0},
        "sibling_sync": {"available": False},
        "concurrency_and_exposure": {"simultaneous_long_short_rate": 0.0, "peak_concurrent_positions": 1},
        "platform_summary": {"apiKeyTag": False},
    }
    decomp_ui = {
        "entry_alpha": {"evaluated_n": 30, "stale_shift_p_value": 0.01},  # +12 pts
        "sizing_alpha": {"evaluated_n": 45, "size_permutation_p_value": 0.005, "sizing_cov_delta": 0.12},  # +10 -> 15 cap
    }
    bot_ui = score_botness_and_archetype(bundle, forensics_ui, {"markout_table": []}, decomp_ui)
    assert bot_ui["bot_score"] == 29.0  # capped from 35.0 -> 29.0!
    assert bot_ui["verdict"] == "DISCRETIONARY_NO_BOT_FINGERPRINT"
    assert "NO_MECHANICAL_EXECUTION_AXIS" in bot_ui["warnings"]

    feas_ui = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution": {}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp=decomp_ui,
        botness=bot_ui,
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert feas_ui["traffic_light"] == "BLACK"
    assert feas_ui["tier"] == "REJECTED_DISCRETIONARY"

    # Contrast: hl_convexity_btc-style cron bot has clock_and_batch_timing = 32.0 > 0 -> NOT capped, maps to GREEN!
    forensics_cron = dict(forensics_ui)
    forensics_cron["clock_regularity"] = {
        "sample_n": 20,
        "strongest_period": None,
        "boundary_lift": 1.0,
        "tied_order_ms_share": 0.0,
        "logical_order_count": 90,
        "logical_order_distinct_utc_days": 85,
        "logical_order_rayleigh_R": 0.96,
        "logical_order_rayleigh_p": 1e-35,
        "clock_score": 0.96,
    }
    bot_cron = score_botness_and_archetype(bundle, forensics_cron, {"markout_table": []}, {"entry_alpha": {}, "sizing_alpha": {}})
    assert bot_cron["bot_score"] >= 32.0
    assert bot_cron["verdict"] in ("LIKELY_SYSTEMATIC_OR_SEMI_AUTO", "CONFIRMED_SYSTEMATIC_BOT")
    assert "NO_MECHANICAL_EXECUTION_AXIS" not in bot_cron["warnings"]
    feas_cron = compute_feasibility_and_barriers(
        bundle=bundle,
        forensics={"execution": {}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness=bot_cron,
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert feas_cron["traffic_light"] == "GREEN"


def test_v042_hidden_pre_era_tail_risk_strictly_below_until_ms() -> None:
    from rea_quant.ingest import slice_ledger_bundle
    from rea_quant.schema import EquityPoint

    day_ms = 86_400_000
    t0 = 1_735_689_600_000
    since_ms = t0 + 30 * day_ms
    until_ms = t0 + 60 * day_ms

    # Part A: Pre-era blowup (-65% trade AND -42% chart MDD strictly < until_ms) triggers HIDDEN_PRE_ERA_TAIL_RISK!
    pre_blow = _make_pos("pre_blow", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", t0 + 5 * day_ms, t0 + 6 * day_ms, 100.0, 35.0, -65.0)
    pre_blow.return_pct_unlev = -0.65
    post_clean = [
        _make_pos(f"post_{i}", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", since_ms + i * day_ms, since_ms + i * day_ms + 3_600_000, 100.0, 102.0, 2.0)
        for i in range(15)
    ]
    for p in post_clean:
        p.return_pct_unlev = 0.02

    b_hit = LedgerBundle(
        name="hidden_blowup",
        venue="binance_copy",
        account_id="acc",
        source_path=".",
        source_sha256="hbsha",
        positions=[pre_blow, *post_clean],
        equity_curve=[
            EquityPoint(timestamp_ms=t0 + 1 * day_ms, equity_usd=10_000.0, twr_index=1.0),
            EquityPoint(timestamp_ms=t0 + 6 * day_ms, equity_usd=5_800.0, twr_index=0.58),  # -42% MDD < until_ms!
            EquityPoint(timestamp_ms=since_ms + 5 * day_ms, equity_usd=9_000.0, twr_index=0.90),
        ],
        market_ohlcv={"BTCUSDT": _make_ohlcv_df(t0, 200, bar_ms=3_600_000)},
    )
    slice_ledger_bundle(b_hit, since_ms=since_ms, until_ms=until_ms)
    pe = b_hit.metadata["pre_era_tail_risk"]
    assert pe["triggered"] is True
    assert pe["pre_era_worst_pos_return"] == pytest.approx(-0.65)
    assert pe["full_history_mtm_mdd"] == pytest.approx(-0.42)

    feas_hit = compute_feasibility_and_barriers(
        bundle=b_hit,
        forensics={"execution": {}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness={"bot_score": 60.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT"},
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert "HIDDEN_PRE_ERA_TAIL_RISK" in feas_hit["barrier_codes"]
    pe_bar = next(b for b in feas_hit["barriers"] if b["code"] == "HIDDEN_PRE_ERA_TAIL_RISK")
    assert pe_bar["severity"] == "WARNING"

    # Part B: Anti-Lookahead Mutation Canary — catastrophic crash STRICTLY >= until_ms MUST NOT leak!
    pre_ok = _make_pos("pre_ok", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", t0 + 5 * day_ms, t0 + 6 * day_ms, 100.0, 95.0, -5.0)
    pre_ok.return_pct_unlev = -0.05
    # Position opened < since_ms but closed >= until_ms with -95% crash MUST NOT leak!
    fut_close_pos = _make_pos("fut_close", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", t0 + 10 * day_ms, until_ms + 2 * day_ms, 100.0, 5.0, -95.0)
    fut_close_pos.return_pct_unlev = -0.95
    # Position opened >= until_ms with -99% crash MUST NOT leak!
    fut_open_pos = _make_pos("fut_open", "binance_copy", "acc", "BTCUSDT", "BTCUSDT", until_ms + 3 * day_ms, until_ms + 4 * day_ms, 100.0, 1.0, -99.0)
    fut_open_pos.return_pct_unlev = -0.99

    b_clean = LedgerBundle(
        name="no_leak_future_crash",
        venue="binance_copy",
        account_id="acc",
        source_path=".",
        source_sha256="nlsha",
        positions=[pre_ok, fut_close_pos, fut_open_pos, *post_clean],
        equity_curve=[
            EquityPoint(timestamp_ms=t0 + 1 * day_ms, equity_usd=10_000.0, twr_index=1.0),
            EquityPoint(timestamp_ms=t0 + 6 * day_ms, equity_usd=9_600.0, twr_index=0.96),  # -4% MDD < until_ms
            EquityPoint(timestamp_ms=until_ms + 1 * day_ms, equity_usd=1_500.0, twr_index=0.15),  # -85% FUTURE crash >= until_ms!
        ],
        market_ohlcv={"BTCUSDT": _make_ohlcv_df(t0, 200, bar_ms=3_600_000)},
        metadata={
            "platform_charts": {
                "ROI_365D": [
                    {"dateTime": t0 + 1 * day_ms, "value": 0.0},
                    {"dateTime": t0 + 10 * day_ms, "value": -3.0},
                    {"dateTime": until_ms + 5 * day_ms, "value": -80.0},  # FUTURE chart crash >= until_ms!
                ]
            }
        },
    )
    slice_ledger_bundle(b_clean, since_ms=since_ms, until_ms=until_ms)
    pe_clean = b_clean.metadata["pre_era_tail_risk"]
    assert pe_clean["triggered"] is False
    assert pe_clean["pre_era_worst_pos_return"] == pytest.approx(-0.05)
    assert pe_clean["full_history_mtm_mdd"] > -0.10
    # Platform chart points >= until_ms must also be truncated out of metadata!
    assert all(int(pt["dateTime"]) < until_ms for pt in b_clean.metadata["platform_charts"]["ROI_365D"])

    feas_clean = compute_feasibility_and_barriers(
        bundle=b_clean,
        forensics={"execution": {}, "order_forensics": {"orders_truncated": False}},
        markout={},
        decomp={},
        botness={"bot_score": 60.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT"},
        obs={"verdict": "OBSERVABLE", "warnings": []},
        universe_audit={"warnings": []},
    )
    assert "HIDDEN_PRE_ERA_TAIL_RISK" not in feas_clean["barrier_codes"]
    assert feas_clean["traffic_light"] == "GREEN"
