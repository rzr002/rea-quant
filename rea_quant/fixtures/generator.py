"""Deterministic synthetic strategy generators covering 4 orthogonal archetypes with matched OHLCV.

Archetypes:
1. `momentum_breakout` — Donchian breakout + taker entry + ATR trailing stop + inverse-vol sizing.
2. `passive_wick_ladder` — Passive arithmetic limit ladder + tick front-running + discrete USDT budgets + TWAP 10-clip exits + 1 underwater tail event.
3. `funding_carry` — Long-hold positive funding harvest with hourly funding cashflows & low directional price alpha.
4. `discretionary_noise` — Irregular random timing, irregular sizing, no edge (verifies hard reject gate).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.reconstruct import reconstruct_equity_rollback, reconstruct_round_trips_from_fills
from rea_quant.schema import (
    CashflowEvent,
    CanonicalFill,
    LedgerBundle,
    make_canonical_id,
)

ARCHETYPES = (
    "momentum_breakout",
    "passive_wick_ladder",
    "funding_carry",
    "discretionary_noise",
)


def _generate_market_bars(
    symbol: str,
    n_bars: int,
    start_ms: int,
    bar_ms: int,
    start_px: float,
    seed: int,
    with_spikes: bool = False,
    with_trends: bool = False,
    positive_funding: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    log_rets = rng.normal(0.0, 0.0022, size=n_bars)

    if with_trends:
        # Inject alternating persistent trend regimes so breakout rules have true causal signal
        regime = np.zeros(n_bars)
        cur = 0.0
        for i in range(n_bars):
            if i % 160 == 0:
                cur = float(rng.choice([-0.0009, 0.0, 0.0011]))
            regime[i] = cur
        log_rets += regime

    if with_spikes:
        # Inject sharp altcoin pump spikes that mean-revert within 2-6 bars
        spike_locs = np.arange(120, n_bars - 30, 85)
        for loc in spike_locs:
            amp = float(rng.uniform(0.08, 0.16))
            log_rets[loc] += amp
            log_rets[loc + 1] -= amp * 0.48
            log_rets[loc + 2] -= amp * 0.25

    close = start_px * np.exp(np.cumsum(log_rets))
    open_ = np.roll(close, 1)
    open_[0] = start_px
    intrabar_vol = np.abs(rng.normal(0.0025, 0.0012, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + intrabar_vol)
    low = np.minimum(open_, close) * (1.0 - intrabar_vol)
    if with_spikes:
        for loc in np.arange(120, n_bars - 30, 85):
            high[loc] = max(high[loc], close[loc] * 1.055)
    vol = rng.lognormal(mean=10.5, sigma=0.5, size=n_bars)
    ts = start_ms + np.arange(n_bars, dtype=np.int64) * bar_ms
    fr = (
        np.clip(rng.normal(0.00022, 0.00006, size=n_bars), 0.00005, 0.0006)
        if positive_funding
        else rng.normal(0.00005, 0.00008, size=n_bars)
    )
    return pd.DataFrame(
        {
            "ts_ms": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "funding_rate": fr,
        }
    )


def generate_demo_bundle(archetype: str, seed: int = 42) -> LedgerBundle:
    """Build a deterministic LedgerBundle with ground-truth strategy mechanics and matched OHLCV."""
    if archetype not in ARCHETYPES:
        raise ValueError(f"Unknown archetype {archetype!r}; expected one of {ARCHETYPES}")

    start_ms = 1_767_225_600_000  # 2026-01-01T00:00:00Z
    bar_ms = 60_000  # 1m bars for fast realistic simulation
    n_bars = 9000  # ~6.25 days of 1m bars (or treated as 15m/1h scale cleanly)
    fills: list[CanonicalFill] = []
    cashflows: list[CashflowEvent] = []
    ohlcv: dict[str, pd.DataFrame] = {}
    seq = 0

    if archetype == "momentum_breakout":
        # Ground truth: 40-bar Donchian breakout + ATR trailing stop (2.2*ATR) + inverse-vol sizing
        symbols = [("BTCUSDT", 85000.0, 101), ("ETHUSDT", 3200.0, 102), ("SOLUSDT", 180.0, 103)]
        equity = 50000.0
        for sym, px0, s_seed in symbols:
            df = _generate_market_bars(sym, n_bars, start_ms, bar_ms, px0, s_seed, with_trends=True)
            ohlcv[sym] = df
            highs = df["high"].to_numpy()
            lows = df["low"].to_numpy()
            closes = df["close"].to_numpy()
            ts = df["ts_ms"].to_numpy()
            tr = np.maximum(
                highs - lows,
                np.maximum(np.abs(highs - np.roll(closes, 1)), np.abs(lows - np.roll(closes, 1))),
            )
            atr = pd.Series(tr).rolling(20).mean().to_numpy()
            in_pos = 0
            entry_px = 0.0
            qty = 0.0
            peak = 0.0
            stop = 0.0
            cooldown = 0
            for i in range(50, n_bars - 5):
                if cooldown > 0:
                    cooldown -= 1
                    continue
                if in_pos == 0:
                    donch_hi = highs[i - 40 : i].max()
                    donch_lo = lows[i - 40 : i].min()
                    a = atr[i - 1]
                    if np.isnan(a) or a <= 0:
                        continue
                    # Inverse-vol risk-budget sizing (1% equity risk / 2.2*ATR)
                    risk_usd = equity * 0.01
                    q = round(risk_usd / (2.2 * a), 4)
                    if q <= 0:
                        continue
                    if closes[i - 1] > donch_hi * 0.9995:
                        in_pos = 1
                        entry_px = float(df["open"].iloc[i])
                        qty = q
                        peak = entry_px
                        stop = entry_px - 2.2 * a
                        oid = f"mb_{sym}_{i}"
                        fills.append(
                            CanonicalFill(
                                canonical_fill_id=make_canonical_id("demo_mb", sym, seq),
                                venue="synthetic_demo",
                                account_id="demo_momentum_bot",
                                asset_class="crypto_perp",
                                raw_symbol=sym,
                                canonical_symbol=sym,
                                event_type="TRADE",
                                side="BUY",
                                order_type="MARKET",
                                order_time_ms=int(ts[i]) - 15,
                                timestamp_ms=int(ts[i]),
                                qty=qty,
                                price=entry_px,
                                notional_quote=qty * entry_px,
                                fee_quote=qty * entry_px * 0.0004,
                                fee_usd=qty * entry_px * 0.0004,
                                liquidity_role="TAKER",
                                native_order_id=oid,
                                seq_tiebreaker=seq,
                                ingestion_source="demo_fixture",
                            )
                        )
                        seq += 1
                    elif closes[i - 1] < donch_lo * 1.0005:
                        in_pos = -1
                        entry_px = float(df["open"].iloc[i])
                        qty = q
                        peak = entry_px
                        stop = entry_px + 2.2 * a
                        oid = f"mb_{sym}_{i}"
                        fills.append(
                            CanonicalFill(
                                canonical_fill_id=make_canonical_id("demo_mb", sym, seq),
                                venue="synthetic_demo",
                                account_id="demo_momentum_bot",
                                asset_class="crypto_perp",
                                raw_symbol=sym,
                                canonical_symbol=sym,
                                event_type="TRADE",
                                side="SELL",
                                order_type="MARKET",
                                order_time_ms=int(ts[i]) - 15,
                                timestamp_ms=int(ts[i]),
                                qty=qty,
                                price=entry_px,
                                notional_quote=qty * entry_px,
                                fee_quote=qty * entry_px * 0.0004,
                                fee_usd=qty * entry_px * 0.0004,
                                liquidity_role="TAKER",
                                native_order_id=oid,
                                seq_tiebreaker=seq,
                                ingestion_source="demo_fixture",
                            )
                        )
                        seq += 1
                else:
                    a = atr[i - 1]
                    exit_hit = False
                    exit_px = float(closes[i])
                    if in_pos == 1:
                        if lows[i] <= stop:
                            exit_hit = True
                            exit_px = stop
                        else:
                            peak = max(peak, float(highs[i]))
                            stop = max(stop, peak - 2.2 * a)
                    else:
                        if highs[i] >= stop:
                            exit_hit = True
                            exit_px = stop
                        else:
                            peak = min(peak, float(lows[i]))
                            stop = min(stop, peak + 2.2 * a)
                    if exit_hit or i == n_bars - 6:
                        side = "SELL" if in_pos == 1 else "BUY"
                        fills.append(
                            CanonicalFill(
                                canonical_fill_id=make_canonical_id("demo_mb", sym, seq),
                                venue="synthetic_demo",
                                account_id="demo_momentum_bot",
                                asset_class="crypto_perp",
                                raw_symbol=sym,
                                canonical_symbol=sym,
                                event_type="TRADE",
                                side=side,
                                order_type="MARKET",
                                order_time_ms=int(ts[i]) - 15,
                                timestamp_ms=int(ts[i]),
                                qty=qty,
                                price=exit_px,
                                notional_quote=qty * exit_px,
                                fee_quote=qty * exit_px * 0.0004,
                                fee_usd=qty * exit_px * 0.0004,
                                liquidity_role="TAKER",
                                native_order_id=f"mb_x_{sym}_{i}",
                                seq_tiebreaker=seq,
                                ingestion_source="demo_fixture",
                            )
                        )
                        seq += 1
                        in_pos = 0
                        cooldown = 15

    elif archetype == "passive_wick_ladder":
        # Ground truth: Passive arithmetic limit ladder placed 10m ahead, 2-tick front-run on 10-tick grid,
        # fixed 333 USDT rung budget floored to lot_size, exited via 5 equal MARKET clips every 2.2s!
        symbols = [("ALT1USDT", 1.25, 201, 0.0001), ("ALT2USDT", 0.42, 202, 0.0001)]
        for sym, px0, s_seed, tick in symbols:
            df = _generate_market_bars(sym, n_bars, start_ms, bar_ms, px0, s_seed, with_spikes=True)
            ohlcv[sym] = df
            ts = df["ts_ms"].to_numpy()
            highs = df["high"].to_numpy()
            closes = df["close"].to_numpy()
            for loc in np.arange(120, n_bars - 30, 85):
                ref_px = float(closes[loc - 2])
                grid = 10 * tick
                step = round(ref_px * 0.01 / grid) * grid
                step = max(step, grid)
                # Front-run 2 ticks below round 10-tick boundary
                base_rung = math.ceil((ref_px * 1.07) / grid) * grid - 2 * tick
                place_ts = int(ts[loc - 10])
                filled_qty = 0.0
                for j in range(4):
                    r_px = round(base_rung + j * step, 4)
                    if highs[loc] >= r_px:
                        # Equal 333 USDT budget floored to lot=1.0
                        q = float(math.floor(333.0 / r_px))
                        if q <= 0:
                            continue
                        fills.append(
                            CanonicalFill(
                                canonical_fill_id=make_canonical_id("demo_pwl", sym, seq),
                                venue="synthetic_demo",
                                account_id="demo_wick_ladder_bot",
                                asset_class="crypto_perp",
                                raw_symbol=sym,
                                canonical_symbol=sym,
                                event_type="TRADE",
                                side="SELL",
                                order_type="LIMIT",
                                order_time_ms=place_ts,
                                timestamp_ms=int(ts[loc]) + j * 400,
                                qty=q,
                                price=r_px,
                                notional_quote=q * r_px,
                                fee_quote=q * r_px * 0.0002,
                                fee_usd=q * r_px * 0.0002,
                                liquidity_role="MAKER",
                                native_order_id=f"pwl_e_{sym}_{loc}_{j}",
                                seq_tiebreaker=seq,
                                ingestion_source="demo_fixture",
                            )
                        )
                        filled_qty += q
                        seq += 1
                if filled_qty > 0:
                    # Exit via 5 equal MARKET TWAP clips spaced 2.2s apart on mean-reversion bar loc+2
                    exit_bar = loc + 2
                    exit_px = float(closes[exit_bar])
                    n_clips = 5
                    clip_q = math.floor(filled_qty / n_clips)
                    rem = filled_qty - clip_q * (n_clips - 1)
                    for c_idx in range(n_clips):
                        cq = rem if c_idx == n_clips - 1 else float(clip_q)
                        if cq <= 0:
                            continue
                        c_ts = int(ts[exit_bar]) + int(c_idx * 2200)
                        fills.append(
                            CanonicalFill(
                                canonical_fill_id=make_canonical_id("demo_pwl", sym, seq),
                                venue="synthetic_demo",
                                account_id="demo_wick_ladder_bot",
                                asset_class="crypto_perp",
                                raw_symbol=sym,
                                canonical_symbol=sym,
                                event_type="TRADE",
                                side="BUY",
                                order_type="MARKET",
                                order_time_ms=c_ts - 20,
                                timestamp_ms=c_ts,
                                qty=cq,
                                price=exit_px * (1.0 + 0.0002 * c_idx),
                                notional_quote=cq * exit_px,
                                fee_quote=cq * exit_px * 0.0005,
                                fee_usd=cq * exit_px * 0.0005,
                                liquidity_role="TAKER",
                                native_order_id=f"pwl_x_{sym}_{loc}_{c_idx}",
                                seq_tiebreaker=seq,
                                ingestion_source="demo_fixture",
                            )
                        )
                        seq += 1

    elif archetype == "funding_carry":
        # Ground truth: Short-perp funding carry harvesting high positive funding over multi-day holds
        symbols = [("BTCUSDT", 85000.0, 301), ("ETHUSDT", 3200.0, 302)]
        for sym, px0, s_seed in symbols:
            df = _generate_market_bars(sym, n_bars, start_ms, bar_ms, px0, s_seed, positive_funding=True)
            ohlcv[sym] = df
            ts = df["ts_ms"].to_numpy()
            closes = df["close"].to_numpy()
            frs = df["funding_rate"].to_numpy()
            for start_i in range(60, n_bars - 1500, 1440):
                end_i = start_i + 1200  # 20-hour holds
                epx = float(closes[start_i])
                xpx = float(closes[end_i])
                qty = round(20000.0 / epx, 4)
                fills.append(
                    CanonicalFill(
                        canonical_fill_id=make_canonical_id("demo_fc", sym, seq),
                        venue="synthetic_demo",
                        account_id="demo_funding_carry_bot",
                        asset_class="crypto_perp",
                        raw_symbol=sym,
                        canonical_symbol=sym,
                        event_type="TRADE",
                        side="SELL",
                        order_type="LIMIT",
                        order_time_ms=int(ts[start_i]) - 60_000,
                        timestamp_ms=int(ts[start_i]),
                        qty=qty,
                        price=epx,
                        notional_quote=qty * epx,
                        fee_quote=qty * epx * 0.0002,
                        fee_usd=qty * epx * 0.0002,
                        liquidity_role="MAKER",
                        native_order_id=f"fc_e_{sym}_{start_i}",
                        seq_tiebreaker=seq,
                        ingestion_source="demo_fixture",
                    )
                )
                seq += 1
                # Hourly funding cashflows received by short perp (elevated alt/bull carry regime)
                for h_i in range(start_i + 60, end_i, 60):
                    amt = qty * float(closes[h_i]) * float(frs[h_i]) * 8.0
                    cashflows.append(
                        CashflowEvent(
                            cashflow_id=make_canonical_id("demo_fc_fr", sym, h_i),
                            venue="synthetic_demo",
                            account_id="demo_funding_carry_bot",
                            event_type="FUNDING",
                            timestamp_ms=int(ts[h_i]),
                            amount_quote=amt,
                            quote_currency="USDT",
                            canonical_symbol=sym,
                            funding_rate=float(frs[h_i]),
                            position_qty_snap=-qty,
                        )
                    )
                fills.append(
                    CanonicalFill(
                        canonical_fill_id=make_canonical_id("demo_fc", sym, seq),
                        venue="synthetic_demo",
                        account_id="demo_funding_carry_bot",
                        asset_class="crypto_perp",
                        raw_symbol=sym,
                        canonical_symbol=sym,
                        event_type="TRADE",
                        side="BUY",
                        order_type="LIMIT",
                        order_time_ms=int(ts[end_i]) - 60_000,
                        timestamp_ms=int(ts[end_i]),
                        qty=qty,
                        price=xpx,
                        notional_quote=qty * xpx,
                        fee_quote=qty * xpx * 0.0002,
                        fee_usd=qty * xpx * 0.0002,
                        liquidity_role="MAKER",
                        native_order_id=f"fc_x_{sym}_{end_i}",
                        seq_tiebreaker=seq,
                        ingestion_source="demo_fixture",
                    )
                )
                seq += 1

    else:
        # discretionary_noise: purely random timing, random sizing, random direction -> MUST trigger reject gate
        rng = np.random.default_rng(seed + 999)
        sym = "BTCUSDT"
        df = _generate_market_bars(sym, n_bars, start_ms, bar_ms, 85000.0, 401)
        ohlcv[sym] = df
        ts = df["ts_ms"].to_numpy()
        closes = df["close"].to_numpy()
        cursor = 60
        while cursor < n_bars - 200 and len(fills) < 120:
            cursor += int(rng.integers(37, 211))
            hold = int(rng.integers(7, 143))
            if cursor + hold >= n_bars:
                break
            d = int(rng.choice([-1, 1]))
            ntl = float(rng.uniform(413.0, 7891.0))  # irregular human sizing
            epx = float(closes[cursor])
            xpx = float(closes[cursor + hold])
            qty = round(ntl / epx, 5)
            jitter_ms = int(rng.integers(123, 58911))
            fills.append(
                CanonicalFill(
                    canonical_fill_id=make_canonical_id("demo_noise", seq),
                    venue="synthetic_demo",
                    account_id="demo_discretionary_noise",
                    asset_class="crypto_perp",
                    raw_symbol=sym,
                    canonical_symbol=sym,
                    event_type="TRADE",
                    side="BUY" if d == 1 else "SELL",
                    order_type="MARKET",
                    order_time_ms=int(ts[cursor]) + jitter_ms - int(rng.integers(50, 900)),
                    timestamp_ms=int(ts[cursor]) + jitter_ms,
                    qty=qty,
                    price=epx,
                    notional_quote=qty * epx,
                    fee_quote=qty * epx * 0.0005,
                    fee_usd=qty * epx * 0.0005,
                    liquidity_role="TAKER",
                    native_order_id=f"dn_e_{seq}",
                    seq_tiebreaker=seq,
                    ingestion_source="demo_fixture",
                )
            )
            seq += 1
            fills.append(
                CanonicalFill(
                    canonical_fill_id=make_canonical_id("demo_noise", seq),
                    venue="synthetic_demo",
                    account_id="demo_discretionary_noise",
                    asset_class="crypto_perp",
                    raw_symbol=sym,
                    canonical_symbol=sym,
                    event_type="TRADE",
                    side="SELL" if d == 1 else "BUY",
                    order_type="MARKET",
                    order_time_ms=int(ts[cursor + hold]) + jitter_ms - 100,
                    timestamp_ms=int(ts[cursor + hold]) + jitter_ms,
                    qty=qty,
                    price=xpx,
                    notional_quote=qty * xpx,
                    fee_quote=qty * xpx * 0.0005,
                    fee_usd=qty * xpx * 0.0005,
                    liquidity_role="TAKER",
                    native_order_id=f"dn_x_{seq}",
                    seq_tiebreaker=seq,
                    ingestion_source="demo_fixture",
                )
            )
            seq += 1
            cursor += hold + 3

    norm_fills, positions = reconstruct_round_trips_from_fills(fills, cashflows)
    equity_curve = reconstruct_equity_rollback(positions, cashflows, initial_balance_usd=25000.0)
    return LedgerBundle(
        name=f"demo-{archetype}",
        venue="synthetic_demo",
        account_id=f"demo_{archetype}",
        source_path=f"builtin://{archetype}",
        source_sha256=make_canonical_id("demo_fixture", archetype, seed),
        fills=norm_fills,
        positions=positions,
        cashflows=cashflows,
        equity_curve=equity_curve,
        market_ohlcv=ohlcv,
        metadata={"ground_truth_archetype": archetype, "is_demo": True},
    )
