"""Unit & causal canary tests for rea-quant v0.5.0 upgrades (`G-01`..`G-08`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import rea_quant
from rea_quant.forensics.botness import score_botness_and_archetype
from rea_quant.forensics.execution import (
    _clock_regularity_forensics,
    _ladder_and_tick_forensics,
    run_execution_forensics,
)
from rea_quant.ingest import load_local_market_context, slice_ledger_bundle
from rea_quant.ingest import market_data as mkt_mod
from rea_quant.reverse.exit_tournament import _select_cta_entry_primitive
from rea_quant.reverse.kernels import CTA_ENTRY_PRIMITIVES, compute_cta_primitive_signals
from rea_quant.reverse.kernels.asymmetric_cta import run_asymmetric_cta_kernel
from rea_quant.reverse.observability import _evaluate_direction_observability, run_observability_ceiling
from rea_quant.reverse.replicate import run_replication
from rea_quant.schema import CanonicalFill, CanonicalPosition, LedgerBundle, make_canonical_id


def _make_ohlcv_df(
    start_ts_ms: int,
    n: int,
    bar_ms: int = 3_600_000,
    closes: np.ndarray | None = None,
    spread_pct: float = 0.004,
    volume: float = 1_000.0,
    funding_rate: float | np.ndarray | None = None,
) -> pd.DataFrame:
    ts = start_ts_ms + np.arange(n, dtype=np.int64) * bar_ms
    if closes is None:
        closes = 100.0 + np.linspace(0.0, 5.0, n)
    c = np.asarray(closes, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    hi = np.maximum(o, c) * (1.0 + spread_pct)
    lo = np.minimum(o, c) * (1.0 - spread_pct)
    vol = np.full(n, float(volume), dtype=float)
    data: dict[str, Any] = {
        "ts_ms": ts,
        "open": o,
        "high": hi,
        "low": lo,
        "close": c,
        "volume": vol,
        "quote_volume": vol * c,
    }
    if funding_rate is not None:
        if np.ndim(funding_rate) == 0:
            data["funding_rate"] = np.full(n, float(funding_rate), dtype=float)
        else:
            data["funding_rate"] = np.asarray(funding_rate, dtype=float)
    df = pd.DataFrame(data)
    df.attrs["bar_interval_sec"] = bar_ms / 1000.0
    df.attrs["series_type"] = "ohlcv"
    return df


def _make_pos(
    rt_id: str,
    symbol: str,
    open_ts_ms: int,
    close_ts_ms: int | None,
    direction: str = "LONG",
    entry_px: float = 100.0,
    exit_px: float | None = 102.0,
    qty: float = 10.0,
    entry_mode: str = "IMMEDIATE_MARKET",
    reconciled_fills: list[CanonicalFill] | None = None,
    flags: list[str] | None = None,
    status: str = "CLOSED",
) -> CanonicalPosition:
    sdir = 1.0 if direction == "LONG" else -1.0
    gpnl = sdir * (exit_px - entry_px) * qty if exit_px is not None else 0.0
    return CanonicalPosition(
        round_trip_id=rt_id,
        venue="test",
        account_id="acc",
        asset_class="crypto_perp",
        canonical_symbol=symbol,
        raw_symbol=symbol,
        direction=direction,
        status=status,
        open_ts_ms=open_ts_ms,
        close_ts_ms=close_ts_ms,
        hold_duration_sec=((close_ts_ms - open_ts_ms) / 1000.0) if close_ts_ms is not None else None,
        entry_order_count=1,
        exit_order_count=1 if close_ts_ms is not None else 0,
        raw_fill_count=len(reconciled_fills or []),
        max_qty=qty,
        total_entry_qty=qty,
        total_exit_qty=qty if close_ts_ms is not None else 0.0,
        avg_entry_price=entry_px,
        initial_entry_price=entry_px,
        avg_exit_price=exit_px,
        peak_notional_usd=qty * entry_px,
        gross_pnl_quote=gpnl,
        total_fees_quote=0.5,
        total_funding_quote=0.0,
        net_pnl_quote=gpnl - 0.5,
        return_pct_unlev=(gpnl - 0.5) / max(qty * entry_px, 1e-9),
        reconciled_fills=list(reconciled_fills or []),
        entry_mode=entry_mode,
        flags=list(flags or []),
    )


# ---------------------------------------------------------------------------
# G-01: `ema_cross` primitive in kernels/__init__.py & asymmetric_cta.py
# ---------------------------------------------------------------------------


def test_g01_ema_cross_causality_validation_and_selector() -> None:
    assert "ema_cross" in CTA_ENTRY_PRIMITIVES
    assert CTA_ENTRY_PRIMITIVES[0] == "donchian_breakout"

    t0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
    bar_ms = 3_600_000
    n = 160
    # Smooth sine wave producing clean bullish and bearish EMA crossovers after warmup
    x = np.linspace(0.0, 5.0 * np.pi, n)
    closes = 100.0 + 15.0 * np.sin(x)
    df = _make_ohlcv_df(t0, n, bar_ms=bar_ms, closes=closes, spread_pct=0.002)

    # 1. Validation errors for invalid fast/slow spans
    for bad_fast, bad_slow in [(1, 21), (0, 10), (21, 21), (25, 21), (True, 21), (9, False)]:
        with pytest.raises(ValueError):
            compute_cta_primitive_signals(df, entry_primitive="ema_cross", fast_ema_span=bad_fast, slow_ema_span=bad_slow)
        with pytest.raises(ValueError):
            run_asymmetric_cta_kernel(
                {"AAAUSDT": df},
                params={"entry_primitive": "ema_cross", "fast_ema_span": bad_fast, "slow_ema_span": bad_slow},
            )

    # 2. Exact shift(1)/shift(2) crossover formula & warmup guard
    fast_span, slow_span, atr_p = 5, 14, 10
    sig_l, sig_s, _, _ = compute_cta_primitive_signals(
        df,
        entry_primitive="ema_cross",
        atr_period=atr_p,
        fast_ema_span=fast_span,
        slow_ema_span=slow_span,
    )
    min_warm = max(slow_span + 2, atr_p + 2)
    assert not sig_l[:min_warm].any()
    assert not sig_s[:min_warm].any()
    assert sig_l.any() and sig_s.any()
    assert not (sig_l & sig_s).any()

    long_bars = np.flatnonzero(sig_l)
    short_bars = np.flatnonzero(sig_s)
    t_long = int(long_bars[0])
    t_short = int(short_bars[0])

    # Manual causal reference check
    c_s = df["close"].astype(float)
    f_ema = c_s.ewm(span=fast_span, adjust=False).mean()
    s_ema = c_s.ewm(span=slow_span, adjust=False).mean()
    assert f_ema.iloc[t_long - 1] > s_ema.iloc[t_long - 1]
    assert f_ema.iloc[t_long - 2] <= s_ema.iloc[t_long - 2]
    assert f_ema.iloc[t_short - 1] < s_ema.iloc[t_short - 1]
    assert f_ema.iloc[t_short - 2] >= s_ema.iloc[t_short - 2]

    # 3. Causal mutation canary: mutating bar >= t_long MUST NOT alter signals <= t_long!
    df_fut = df.copy()
    df_fut.loc[t_long:, ["open", "high", "low", "close"]] *= 0.25
    sig_l_fut, sig_s_fut, _, _ = compute_cta_primitive_signals(
        df_fut,
        entry_primitive="ema_cross",
        atr_period=atr_p,
        fast_ema_span=fast_span,
        slow_ema_span=slow_span,
    )
    assert np.array_equal(sig_l[: t_long + 1], sig_l_fut[: t_long + 1])
    assert np.array_equal(sig_s[: t_long + 1], sig_s_fut[: t_long + 1])

    # Mutating bar t_long - 1 MUST alter sig_l[t_long] (proves true dependence on t - 1)
    df_prev = df.copy()
    df_prev.loc[t_long - 1, ["open", "high", "low", "close"]] = 10.0
    sig_l_prev, _, _, _ = compute_cta_primitive_signals(
        df_prev,
        entry_primitive="ema_cross",
        atr_period=atr_p,
        fast_ema_span=fast_span,
        slow_ema_span=slow_span,
    )
    assert bool(sig_l_prev[t_long]) is False

    # 4. End-to-end asymmetric_cta wiring & kernel-level mutation canary
    cta_params = {
        "entry_primitive": "ema_cross",
        "fast_ema_span": fast_span,
        "slow_ema_span": slow_span,
        "atr_period": atr_p,
        "directions": ["LONG", "SHORT"],
        "init_sl_atr": 5.0,
        "enable_pyramiding": False,
        "cooldown_bars": 0,
    }
    res_base = run_asymmetric_cta_kernel({"AAAUSDT": df}, params=cta_params)
    assert res_base["headline"]["trades_count"] >= 2
    first_trade = res_base["sim_trades"][0]
    first_open_ts = int(first_trade["open_ts_ms"])
    first_idx = int(np.flatnonzero(df["ts_ms"].to_numpy() == first_open_ts)[0])

    # Mutate close/high/low strictly AFTER open on first_idx (keep open[first_idx] same, no SL hit) -> exact same entry!
    df_kmut = df.copy()
    df_kmut.loc[first_idx, "close"] = float(df.loc[first_idx, "open"]) * 1.001
    df_kmut.loc[first_idx, "high"] = float(df.loc[first_idx, "open"]) * 1.002
    df_kmut.loc[first_idx, "low"] = float(df.loc[first_idx, "open"]) * 0.999
    res_kmut = run_asymmetric_cta_kernel({"AAAUSDT": df_kmut}, params=cta_params)
    assert res_kmut["sim_trades"][0]["open_ts_ms"] == first_open_ts
    assert res_kmut["sim_trades"][0]["entry_px"] == first_trade["entry_px"]

    # 5. `_select_cta_entry_primitive` evaluates `ema_cross` with zero regressions & preserves default
    empty_bundle = LedgerBundle("empty", "test", "acc", ".", "sha")
    def_prim, def_audit = _select_cta_entry_primitive(empty_bundle)
    assert def_prim == "donchian_breakout"
    assert def_audit["selected"] == "donchian_breakout"

    # Build a multi-crossover bundle aligned with default 9/21 ema_cross
    n_long = 500
    x_long = np.linspace(0.0, 20.0 * np.pi, n_long)
    df_sel = _make_ohlcv_df(t0, n_long, bar_ms=bar_ms, closes=100.0 + 18.0 * np.sin(x_long), spread_pct=0.002)
    sl_def, ss_def, _, _ = compute_cta_primitive_signals(df_sel, entry_primitive="ema_cross")
    ema_pos = []
    for k, b in enumerate(np.flatnonzero(sl_def)):
        if b >= 35 and b + 2 < n_long:
            ema_pos.append(_make_pos(f"el_{k}", "AAAUSDT", int(df_sel["ts_ms"].iloc[b]), int(df_sel["ts_ms"].iloc[b + 2]), "LONG"))
    for k, b in enumerate(np.flatnonzero(ss_def)):
        if b >= 35 and b + 2 < n_long:
            ema_pos.append(_make_pos(f"es_{k}", "AAAUSDT", int(df_sel["ts_ms"].iloc[b]), int(df_sel["ts_ms"].iloc[b + 2]), "SHORT"))
    assert len(ema_pos) >= 8
    sel_bundle = LedgerBundle("sel", "test", "acc", ".", "sha", positions=ema_pos, market_ohlcv={"AAAUSDT": df_sel})
    sel_prim, sel_audit = _select_cta_entry_primitive(sel_bundle)
    assert "ema_cross" in sel_audit["primitives"]
    assert sel_prim == "ema_cross"
    assert sel_audit["primitives"]["ema_cross"]["hit_rate"] == 1.0


# ---------------------------------------------------------------------------
# G-02: `fixed_tp_pct` / alias `take_profit_pct` in asymmetric_cta.py
# ---------------------------------------------------------------------------


def _make_breakout_trigger_df(t0: int, n_total: int = 35, bar_ms: int = 3_600_000) -> pd.DataFrame:
    """Create a calm base for bars 0..23, then a clean Donchian breakout on bar 24 -> entry at bar 25 open."""
    closes = np.full(n_total, 100.0, dtype=float)
    closes[24] = 105.0  # close[24] > max(high[4..23]) -> triggers LONG at bar 25 open!
    closes[25:] = 105.0
    df = _make_ohlcv_df(t0, n_total, bar_ms=bar_ms, closes=closes, spread_pct=0.001)
    # Keep bar 0..23 highs <= 100.5 so bar 24 cleanly breaks out
    df.loc[:23, "open"] = 100.0
    df.loc[:23, "high"] = 100.5
    df.loc[:23, "low"] = 99.5
    df.loc[:23, "close"] = 100.0
    df.loc[24, ["open", "high", "low", "close"]] = [100.0, 105.2, 99.9, 105.0]
    df.loc[25:, ["open", "high", "low", "close"]] = [105.0, 105.2, 104.8, 105.0]
    return df


def test_g02_cta_fixed_tp_pct_order_sl_first_worst_dip_and_parity() -> None:
    t0 = 1_735_689_600_000
    bar_ms = 3_600_000
    slip_bps = 10.0  # 0.1%
    slip_rate = slip_bps / 10_000.0
    taker_bps = 5.0

    # 1. Validation errors for non-positive / non-finite / bool TP
    df_val = _make_breakout_trigger_df(t0)
    for bad_key, bad_val in [
        ("fixed_tp_pct", 0.0),
        ("fixed_tp_pct", -2.5),
        ("fixed_tp_pct", float("nan")),
        ("fixed_tp_pct", float("inf")),
        ("fixed_tp_pct", True),
        ("take_profit_pct", 0.0),
        ("take_profit_pct", -1.0),
    ]:
        with pytest.raises(ValueError):
            run_asymmetric_cta_kernel({"AAAUSDT": df_val}, params={bad_key: bad_val})

    # 2. Bit-for-bit parity when fixed_tp_pct is None (no extra keys!)
    df_wave = _make_ohlcv_df(t0, 120, bar_ms=bar_ms, closes=100.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, 120)))
    base_p = {"entry_lookback": 10, "directions": ["LONG", "SHORT"]}
    r_none_omitted = run_asymmetric_cta_kernel({"AAAUSDT": df_wave}, params=base_p)
    r_none_explicit = run_asymmetric_cta_kernel({"AAAUSDT": df_wave}, params={**base_p, "fixed_tp_pct": None})
    assert r_none_omitted["sim_trades"] == r_none_explicit["sim_trades"]
    assert r_none_omitted["headline"] == r_none_explicit["headline"]
    assert r_none_omitted["daily_mtm_df"].equals(r_none_explicit["daily_mtm_df"])
    if r_none_omitted["sim_trades"]:
        assert "tp_px" not in r_none_omitted["sim_trades"][0]

    # 3. Entry-bar SL-first beats TP when BOTH hit on entry bar 25
    df_eb_sl = _make_breakout_trigger_df(t0)
    df_eb_sl.loc[25, ["open", "high", "low", "close"]] = [105.0, 120.0, 90.0, 118.0]
    r_eb_sl = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_eb_sl},
        params={"entry_lookback": 15, "directions": ["LONG"], "init_sl_pct": 5.0, "fixed_tp_pct": 4.0, "enable_pyramiding": False},
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert len(r_eb_sl["sim_trades"]) == 1
    assert r_eb_sl["sim_trades"][0]["exit_reason"] == "init_sl_entrybar"

    # 4. Entry-bar TP: preserves worst intraday dip BEFORE TP, charges full exit fee+slippage, skips close[t] funding!
    df_eb_tp = _make_breakout_trigger_df(t0)
    df_eb_tp["funding_rate"] = 0.0
    df_eb_tp.loc[25, "funding_rate"] = 0.05  # Huge funding that MUST be skipped when exiting intrabar!
    # Entry at 105 * 1.001 = 105.105; SL at -10% (94.59); TP at +4% (~109.3092)
    # Bar dips to 101.0 (-3.9% dip, above SL) then hits 112.0 (>= TP)
    df_eb_tp.loc[25, ["open", "high", "low", "close"]] = [105.0, 112.0, 101.0, 111.0]
    r_eb_tp = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_eb_tp},
        params={"entry_lookback": 15, "directions": ["LONG"], "init_sl_atr": 20.0, "init_sl_pct": 10.0, "fixed_tp_pct": 4.0, "enable_pyramiding": False, "use_convex_trail": False},
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert len(r_eb_tp["sim_trades"]) == 1
    t_eb = r_eb_tp["sim_trades"][0]
    exp_entry = 105.0 * (1.0 + slip_rate)
    exp_tp = exp_entry * 1.04
    assert t_eb["exit_reason"] == "take_profit_entrybar"
    assert t_eb["funding_usd"] == 0.0  # Skipped close[t] funding!
    assert t_eb["exit_px"] == pytest.approx(exp_tp * (1.0 - slip_rate), abs=1e-6)
    assert t_eb["mae_pct"] > 3.5
    assert r_eb_tp["headline"]["realized_mdd_pct"] == 0.0
    assert r_eb_tp["headline"]["peak_intraday_mdd_pct"] < -0.30  # Worst intraday dip (-0.39% eq) recorded BEFORE TP!

    # Alias `take_profit_pct` produces identical results
    r_eb_alias = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_eb_tp},
        params={"entry_lookback": 15, "directions": ["LONG"], "init_sl_atr": 20.0, "init_sl_pct": 10.0, "take_profit_pct": 4.0, "enable_pyramiding": False, "use_convex_trail": False},
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert r_eb_alias["sim_trades"] == r_eb_tp["sim_trades"]

    # 5. Carried-bar `take_profit_gap` fires BEFORE pending pyramid add
    df_gap_tp = _make_breakout_trigger_df(t0)
    # Bar 25 opens 105, closes 107 (enough to queue pending_add since atr ~ 1.0, pyramid_step_atr=0.5), below +5% TP (~110.36)
    df_gap_tp.loc[25, ["open", "high", "low", "close"]] = [105.0, 107.5, 104.8, 107.2]
    # Bar 26 gaps open to 112.0 >= tp_px (~110.36)
    df_gap_tp.loc[26, ["open", "high", "low", "close"]] = [112.0, 113.0, 111.5, 112.5]
    r_gap_tp = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_gap_tp},
        params={
            "entry_lookback": 15,
            "directions": ["LONG"],
            "init_sl_atr": 20.0,
            "init_sl_pct": 15.0,
            "fixed_tp_pct": 5.0,
            "enable_pyramiding": True,
            "pyramid_step_atr": 0.5,
            "max_adds": 2,
            "use_convex_trail": False,
        },
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert len(r_gap_tp["sim_trades"]) == 1
    t_gap = r_gap_tp["sim_trades"][0]
    assert t_gap["exit_reason"] == "take_profit_gap"
    assert t_gap["adds_count"] == 0
    assert r_gap_tp["add_events"] == []
    assert t_gap["exit_px"] == pytest.approx(112.0 * (1.0 - slip_rate), abs=1e-6)

    # 6. Carried-bar pending add skipped when slipped add_px crosses tp_px (open < tp_px <= open*(1+slip))
    df_skip_add = _make_breakout_trigger_df(t0)
    df_skip_add.loc[25, ["open", "high", "low", "close"]] = [105.0, 107.5, 104.8, 107.2]
    # entry_px = 105.105, tp_px (5%) = 110.36025; open=110.30 < tp_px, but open*(1+0.001)=110.4103 >= tp_px!
    df_skip_add.loc[26, ["open", "high", "low", "close"]] = [110.30, 110.34, 110.0, 110.1]
    r_skip_add = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_skip_add},
        params={
            "entry_lookback": 15,
            "directions": ["LONG"],
            "init_sl_atr": 20.0,
            "init_sl_pct": 15.0,
            "fixed_tp_pct": 5.0,
            "enable_pyramiding": True,
            "pyramid_step_atr": 0.5,
            "max_adds": 2,
            "use_convex_trail": False,
        },
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert r_skip_add["add_events"] == []
    assert r_skip_add["sim_trades"][0]["adds_count"] == 0

    # 7. Carried-bar intrabar SL-first beats TP, and intrabar TP preserves worst dip BEFORE TP & skips close funding
    df_cb_both = _make_breakout_trigger_df(t0)
    df_cb_both.loc[25, ["open", "high", "low", "close"]] = [105.0, 105.5, 104.5, 105.2]
    df_cb_both.loc[26, ["open", "high", "low", "close"]] = [105.2, 115.0, 90.0, 114.0]
    r_cb_sl = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_cb_both},
        params={"entry_lookback": 15, "directions": ["LONG"], "init_sl_pct": 8.0, "fixed_tp_pct": 5.0, "enable_pyramiding": False, "use_convex_trail": False},
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert r_cb_sl["sim_trades"][0]["exit_reason"] == "init_sl"

    df_cb_tp = _make_breakout_trigger_df(t0)
    df_cb_tp["funding_rate"] = 0.0
    df_cb_tp.loc[26, "funding_rate"] = 0.05  # Must be skipped when carried bar closes on intrabar TP!
    df_cb_tp.loc[25, ["open", "high", "low", "close"]] = [105.0, 105.5, 104.8, 105.2]
    # Bar 26 dips to 100.0 (-4.9% dip, above -10% SL) then rallies to 112.0 >= +5% TP (~110.36)
    df_cb_tp.loc[26, ["open", "high", "low", "close"]] = [105.2, 112.0, 100.0, 111.5]
    r_cb_tp = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_cb_tp},
        params={"entry_lookback": 15, "directions": ["LONG"], "init_sl_atr": 20.0, "init_sl_pct": 10.0, "fixed_tp_pct": 5.0, "enable_pyramiding": False, "use_convex_trail": False},
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    t_cb = r_cb_tp["sim_trades"][0]
    assert t_cb["exit_reason"] == "take_profit"
    assert t_cb["funding_usd"] == 0.0
    assert t_cb["exit_px"] == pytest.approx(exp_entry * 1.05 * (1.0 - slip_rate), abs=1e-6)
    assert r_cb_tp["headline"]["realized_mdd_pct"] == 0.0
    assert r_cb_tp["headline"]["peak_intraday_mdd_pct"] < -0.30

    # 8. SHORT direction fixed TP (gap & intrabar)
    df_short = _make_breakout_trigger_df(t0)
    df_short.loc[24, ["open", "high", "low", "close"]] = [100.0, 100.1, 94.8, 95.0]  # Donchian breakdown -> SHORT at bar 25
    df_short.loc[25, ["open", "high", "low", "close"]] = [95.0, 95.3, 94.5, 94.8]
    df_short.loc[26, ["open", "high", "low", "close"]] = [94.8, 95.0, 88.0, 89.0]  # Hits -4% SHORT TP (~91.1088)
    r_short = run_asymmetric_cta_kernel(
        {"AAAUSDT": df_short},
        params={"entry_lookback": 15, "directions": ["SHORT"], "init_sl_atr": 20.0, "init_sl_pct": 10.0, "fixed_tp_pct": 4.0, "enable_pyramiding": False, "use_convex_trail": False},
        taker_fee_bps=taker_bps,
        slippage_bps=slip_bps,
    )
    assert len(r_short["sim_trades"]) == 1
    t_sh = r_short["sim_trades"][0]
    exp_sh_entry = 95.0 * (1.0 - slip_rate)
    exp_sh_tp = exp_sh_entry * 0.96
    assert t_sh["direction"] == "SHORT"
    assert t_sh["exit_reason"] == "take_profit"
    assert t_sh["exit_px"] == pytest.approx(exp_sh_tp * (1.0 + slip_rate), abs=1e-6)


# ---------------------------------------------------------------------------
# G-03: HGBC Overwrite Fix in observability.py
# ---------------------------------------------------------------------------


def test_g03_hgbc_sym_fp_free_preservation_and_winning_model_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    import rea_quant.reverse.observability as obs_mod

    # 1. Nonlinear multi-symbol book where true signal lives in `sf_cols` (symmetric two-tail |dist_ema20_atr| >= 1.6):
    #    LogReg is linear -> weak (~0.50); HGBC captures nonlinear signal on BOTH full and sf_cols -> MUST NOT be overwritten!
    rng = np.random.default_rng(2025)
    t0 = 1_735_689_600_000
    bar_ms = 3_600_000
    n = 1000
    ts = t0 + np.arange(n, dtype=np.int64) * bar_ms

    # Two symbols with identical volatility regime (so no fake vol leak) but drastically different liquidity/price scale
    # (quote_volume differs 100x -> strong symbol fingerprint in full features if imbalanced, but signal is on sf_cols)
    market_dfs: dict[str, pd.DataFrame] = {}
    for sym, base_px, vol_mult in (("SYMAUSDT", 10_000.0, 5000.0), ("SYMBUSDT", 10.0, 20.0)):
        rets = rng.normal(0.0, 0.012, size=n)
        c = base_px * np.exp(np.cumsum(rets))
        df = _make_ohlcv_df(t0, n, bar_ms=bar_ms, closes=c, spread_pct=0.005, volume=vol_mult)
        market_dfs[sym] = df

    positions: list[CanonicalPosition] = []
    for sym, df in market_dfs.items():
        feats = obs_mod.build_causal_features(df, symbol=sym)
        # Symmetric two-tail rule purely on scale-free `dist_ema20_atr`: linear mean ~ 0, HGBC separates cleanly!
        d_ema = feats["dist_ema20_atr"].to_numpy(dtype=float)
        cand = np.flatnonzero(np.isfinite(d_ema) & (np.abs(d_ema) >= 1.35) & (np.arange(n) >= 260) & (np.arange(n) < n - 10))
        # Take balanced entries across both symbols (with slight imbalance to test LogReg confounder trap)
        take = cand[::2] if sym == "SYMAUSDT" else cand[::3]
        for k, b in enumerate(take):
            positions.append(_make_pos(f"nl_{sym}_{k}", sym, int(ts[b]), int(ts[b + 2]), "LONG"))

    bundle = LedgerBundle("nl_multi", "test", "acc", ".", "sha", positions=positions, market_ohlcv=market_dfs)
    obs = run_observability_ceiling(bundle)
    lr = obs["long"]
    assert lr["status"] == "OK"
    assert lr["hgbc_mean_fold_roc_auc"] is not None
    assert lr["hgbc_pooled_roc_auc"] is not None
    hgbc_eff = min(lr["hgbc_mean_fold_roc_auc"], lr["hgbc_pooled_roc_auc"])
    lr_eff = min(lr["mean_fold_roc_auc"], lr["pooled_roc_auc"])
    assert hgbc_eff > lr_eff + 0.10, f"Expected HGBC ({hgbc_eff}) to dominate linear LogReg ({lr_eff}) on two-tail rule"
    assert lr["symbol_fingerprint_free_roc_auc"] is not None
    assert lr["symbol_fingerprint_free_roc_auc"] >= 0.72
    assert lr["effective_roc_auc"] >= 0.72
    assert "CONFOUNDED_BY_ACTIVITY_OR_SYMBOL_BASE_RATE" not in lr["warnings"]

    # 2. Winning-model pooled-vs-mean-fold gap check (> 0.08 on winning HGBC flags warning!)
    n_rows = 400
    ts_m = t0 + np.arange(n_rows, dtype=np.int64) * bar_ms
    X_m = rng.normal(0.0, 1.0, size=(n_rows, 5))
    y_m = np.zeros(n_rows, dtype=int)
    y_m[np.linspace(20, n_rows - 20, 40, dtype=int)] = 1
    fnames = ["ret_1", "ret_5", "dist_ema20_atr", "zscore_20", "atr14_pct"]

    def _fake_lr(*_a: Any, **_kw: Any) -> tuple[np.ndarray, int, int, list[float]]:
        probs = np.full(n_rows, 0.5, dtype=float)
        probs[y_m == 1] = 0.52
        return probs, 5, 3, [0.55, 0.55, 0.55, 0.55, 0.55]

    def _fake_hgbc(_ts: Any, X_in: np.ndarray, *_a: Any, **_kw: Any) -> tuple[float, float]:
        # Full features: pooled=0.86, mean_fold=0.72 (gap 0.14 > 0.08 -> winning model activity-confounded!)
        # sf_cols (4 cols): pooled=0.72, mean_fold=0.71 (no sym_fp drop)
        if X_in.shape[1] == 5:
            return 0.86, 0.72
        return 0.72, 0.71

    monkeypatch.setattr(obs_mod, "_run_time_purged_cv_logreg", _fake_lr)
    monkeypatch.setattr(obs_mod, "_run_time_purged_cv_hgbc", _fake_hgbc)
    res_gap = _evaluate_direction_observability(ts_m, X_m, y_m, fnames, bar_ms=bar_ms, unique_symbols_count=2)
    assert res_gap["effective_roc_auc"] == 0.72
    assert res_gap["symbol_fingerprint_free_roc_auc"] == 0.71
    assert "CONFOUNDED_BY_ACTIVITY_OR_SYMBOL_BASE_RATE" in res_gap["warnings"]

    # 3. Negative control when HGBC wins strictly via symbol fingerprint -> clamped to sf_hgbc_eff (~0.51) + warning!
    def _fake_hgbc_confounded(_ts: Any, X_in: np.ndarray, *_a: Any, **_kw: Any) -> tuple[float, float]:
        if X_in.shape[1] == 5:
            return 0.80, 0.79  # HGBC wins on full features (incl. atr14_pct)
        return 0.52, 0.51  # Collapses on sf_cols -> drop 0.28 > 0.08!

    monkeypatch.setattr(obs_mod, "_run_time_purged_cv_hgbc", _fake_hgbc_confounded)
    res_clamped = _evaluate_direction_observability(ts_m, X_m, y_m, fnames, bar_ms=bar_ms, unique_symbols_count=2)
    assert res_clamped["symbol_fingerprint_free_roc_auc"] == pytest.approx(0.55, abs=0.05)
    assert res_clamped["effective_roc_auc"] == res_clamped["symbol_fingerprint_free_roc_auc"]
    assert "CONFOUNDED_BY_ACTIVITY_OR_SYMBOL_BASE_RATE" in res_clamped["warnings"]


# ---------------------------------------------------------------------------
# G-04: Strict Cutoff Anti-Straddle (write path, slice, replicate, read compat)
# ---------------------------------------------------------------------------


def test_g04_strict_cutoff_anti_straddle_write_slice_replicate_and_compat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    day0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
    h_ms = 3_600_000
    d_ms = 86_400_000
    # Mid-bar cutoff: 2025-01-03T12:30:00Z (straddles 1h bar at 12:00, 4h bar at 12:00, 1d bar at 00:00!)
    cutoff_ms = day0 + 2 * d_ms + 12 * h_ms + 1_800_000

    # 1. Write path (`fetch_market_data_for_bundle`): primary 1h, mark, 4h/1d context, funding, OI
    b_bin = LedgerBundle(
        name="cutoff_bin",
        venue="binance_copy",
        account_id="acc",
        source_path=str(tmp_path),
        source_sha256="sha",
        positions=[_make_pos("p1", "BTCUSDT", day0, day0 + 2 * d_ms)],
    )

    def _fake_klines(sym: str, tf: str, start_ms: int, end_ms: int, endpoint: str = "klines", **_kw: Any) -> pd.DataFrame:
        step = mkt_mod._tf_to_ms(tf)
        n_bars = int((cutoff_ms - day0) // step) + 3
        return _make_ohlcv_df(day0, n_bars, bar_ms=step)

    def _fake_funding(sym: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "funding_time_ms": [cutoff_ms - h_ms, cutoff_ms - 1, cutoff_ms, cutoff_ms + 1],
                "funding_rate": [0.0001, 0.0002, 0.0003, 0.0004],
            }
        )

    def _fake_oi(sym: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "ts_ms": [cutoff_ms - h_ms, cutoff_ms - 1, cutoff_ms, cutoff_ms + h_ms],
                "open_interest_usd": [1e7, 1.1e7, 1.2e7, 1.3e7],
            }
        )

    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_klines_rest", _fake_klines)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_funding_rest", _fake_funding)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_oi_rest", _fake_oi)

    mkt_out = tmp_path / "mkt_cutoff"
    mkt_mod.fetch_market_data_for_bundle(
        b_bin,
        mkt_out,
        tf="1h",
        benchmark=None,
        include_mark_price=True,
        include_funding=True,
        include_oi=True,
        context_tfs=["4h", "1d"],
        cutoff_utc=cutoff_ms,
        sleep_sec=0.0,
    )

    df_1h = pd.read_csv(mkt_out / "BTCUSDT.csv.gz")
    assert ((df_1h["ts_ms"] + h_ms - 1) <= cutoff_ms).all()
    assert int(df_1h["ts_ms"].max()) == day0 + 2 * d_ms + 11 * h_ms  # 12:00 straddling bar dropped!

    df_4h = pd.read_csv(mkt_out / "4h" / "BTCUSDT.csv.gz")
    assert ((df_4h["ts_ms"] + 4 * h_ms - 1) <= cutoff_ms).all()
    assert int(df_4h["ts_ms"].max()) == day0 + 2 * d_ms + 8 * h_ms  # 12:00 4h bar dropped!

    df_1d = pd.read_csv(mkt_out / "1d" / "BTCUSDT.csv.gz")
    assert ((df_1d["ts_ms"] + d_ms - 1) <= cutoff_ms).all()
    assert int(df_1d["ts_ms"].max()) == day0 + 1 * d_ms  # Day 2 (2025-01-03) straddling bar dropped!

    df_fr = pd.read_csv(mkt_out / "funding" / "BTCUSDT_funding.csv.gz")
    assert (df_fr["funding_time_ms"] < cutoff_ms).all()
    assert len(df_fr) == 2

    df_oi = pd.read_csv(mkt_out / "oi" / "BTCUSDT_oi.csv.gz")
    assert (df_oi["ts_ms"] < cutoff_ms).all()
    assert len(df_oi) == 2

    # 2. Polymarket price history write path: strict `< cutoff_ts_ms`
    b_poly = LedgerBundle(
        name="cutoff_poly",
        venue="polymarket",
        account_id="w1",
        source_path=str(tmp_path),
        source_sha256="sha",
        positions=[
            CanonicalPosition(
                round_trip_id="pm1",
                venue="polymarket",
                account_id="w1",
                asset_class="prediction",
                canonical_symbol="evt:Yes",
                raw_symbol="1234567890123",
                direction="LONG",
                status="CLOSED",
                open_ts_ms=day0,
                close_ts_ms=day0 + h_ms,
                hold_duration_sec=3600.0,
                entry_order_count=1,
                exit_order_count=1,
                raw_fill_count=2,
                max_qty=100.0,
                total_entry_qty=100.0,
                total_exit_qty=100.0,
                avg_entry_price=0.5,
                initial_entry_price=0.5,
                avg_exit_price=0.6,
                peak_notional_usd=50.0,
                gross_pnl_quote=10.0,
                total_fees_quote=0.0,
                total_funding_quote=0.0,
                net_pnl_quote=10.0,
                return_pct_unlev=0.2,
            )
        ],
    )

    def _fake_poly(tid: str, sym: str, start_ms: int, end_ms: int, **_kw: Any) -> dict[str, Any]:
        return {
            "token_id": tid,
            "canonical_symbol": sym,
            "bucket_seconds": 60,
            "data": [
                {"t": int((cutoff_ms - 60_000) // 1000), "p": 0.51},
                {"t": int(cutoff_ms // 1000), "p": 0.55},  # exact cutoff -> MUST be dropped!
                {"t": int((cutoff_ms + 60_000) // 1000), "p": 0.60},
            ],
        }

    monkeypatch.setattr(mkt_mod, "_fetch_polymarket_prices_history", _fake_poly)
    poly_out = tmp_path / "poly_mkt"
    mkt_mod.fetch_market_data_for_bundle(b_poly, poly_out, cutoff_utc=cutoff_ms, sleep_sec=0.0)
    saved_poly = json.loads((poly_out / "1234567890123.json").read_text(encoding="utf-8"))
    assert len(saved_poly["data"]) == 1
    assert saved_poly["data"][0]["t"] == int((cutoff_ms - 60_000) // 1000)

    # 3. Read-side backward compatibility: legacy v0.4 dir with bar opening at ts == cutoff_ts_ms loads cleanly; ts > cutoff raises!
    legacy_dir = tmp_path / "legacy_v04"
    legacy_dir.mkdir()
    _make_ohlcv_df(day0, 5, bar_ms=h_ms).to_csv(legacy_dir / "BTCUSDT.csv.gz", index=False, compression="gzip")
    legacy_cutoff = day0 + 4 * h_ms  # Exact open ts of last bar (passes max_ts <= cutoff_ts_ms!)
    (legacy_dir / "universe_manifest.json").write_text(
        json.dumps({"cutoff_ts_ms": legacy_cutoff}), encoding="utf-8"
    )
    ctx_ok = load_local_market_context(legacy_dir, enforce_manifest_cutoff=True)
    assert len(ctx_ok["ohlcv"]["BTCUSDT"]) == 5

    (legacy_dir / "universe_manifest.json").write_text(
        json.dumps({"cutoff_ts_ms": legacy_cutoff - 1}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="cutoff violation"):
        load_local_market_context(legacy_dir, enforce_manifest_cutoff=True)

    # 4. `slice_ledger_bundle` mid-bar `--until` anti-straddle on 1h/4h/1d + probability_curve / len<2 exemption
    df_prob = pd.DataFrame(
        {"ts_ms": [day0, day0 + 600_000, day0 + 1_200_000], "open": [0.5, 0.55, 0.6], "high": [0.5, 0.55, 0.6], "low": [0.5, 0.55, 0.6], "close": [0.5, 0.55, 0.6], "volume": [0.0, 0.0, 0.0]}
    )
    df_prob.attrs["series_type"] = "probability_curve"
    df_prob.attrs["bar_interval_sec"] = 600.0
    df_single = _make_ohlcv_df(day0, 1, bar_ms=d_ms)

    b_slice = LedgerBundle(
        name="slice_straddle",
        venue="test",
        account_id="acc",
        source_path=".",
        source_sha256="sha",
        market_ohlcv={
            "H1USDT": _make_ohlcv_df(day0, 80, bar_ms=h_ms),
            "H4USDT": _make_ohlcv_df(day0, 25, bar_ms=4 * h_ms),
            "D1USDT": _make_ohlcv_df(day0, 10, bar_ms=d_ms),
            "PROB:Yes": df_prob,
            "ONEUSDT": df_single,
        },
    )
    slice_ledger_bundle(b_slice, until_ms=cutoff_ms)
    assert ((b_slice.market_ohlcv["H1USDT"]["ts_ms"] + h_ms - 1) <= cutoff_ms).all()
    assert ((b_slice.market_ohlcv["H4USDT"]["ts_ms"] + 4 * h_ms - 1) <= cutoff_ms).all()
    assert ((b_slice.market_ohlcv["D1USDT"]["ts_ms"] + d_ms - 1) <= cutoff_ms).all()
    assert len(b_slice.market_ohlcv["PROB:Yes"]) == 3  # probability_curve exempted from bar_ms straddle drop
    assert len(b_slice.market_ohlcv["ONEUSDT"]) == 1  # len(df) < 2 exempted

    # 5. `run_replication` mid-bar `--until` anti-straddle drops straddling 1d bar
    rep_mkt = tmp_path / "rep_mkt"
    rep_mkt.mkdir()
    _make_ohlcv_df(day0, 60, bar_ms=d_ms, closes=100.0 + np.arange(60, dtype=float)).to_csv(
        rep_mkt / "BTCUSDT.csv.gz", index=False, compression="gzip"
    )
    spec_path = tmp_path / "strategy_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "archetype": "trend_momentum_breakout",
                "kernel_params": {"asymmetric_cta": {"entry_lookback": 10, "directions": ["LONG"]}},
                "hardened_spec": {"enabled_directions": ["LONG"]},
            }
        ),
        encoding="utf-8",
    )
    until_mid_day45 = day0 + 45 * d_ms + 12 * h_ms  # Mid-day of day 45 -> day 45 bar MUST be dropped!
    rep_res = run_replication(
        spec_path,
        rep_mkt,
        out_dir=tmp_path / "rep_out",
        until=until_mid_day45,
        eval_tag="DEV",
    )
    assert rep_res["report"]["window"]["end_ts_ms"] == day0 + 44 * d_ms


# ---------------------------------------------------------------------------
# G-05: Asymmetric Post-Close Clock Window + Binomial Test + distinct_boundaries
# ---------------------------------------------------------------------------


def test_g05_asymmetric_post_close_clock_binomial_and_distinct_boundaries() -> None:
    t0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z (exact 1h & 4h boundary)
    h_ms = 3_600_000

    # 1. Post-close 1h bot filling at +45s..+110s after 12 distinct 1h boundaries (old ±30s missed 100% of these!)
    pos_1h_post = [
        _make_pos(f"h1_{k}", "AAAUSDT", t0 + (k * 3 + 1) * h_ms + (45 + (k % 6) * 10) * 1_000, t0 + (k * 3 + 2) * h_ms)
        for k in range(12)
    ]
    clk_1h = _clock_regularity_forensics(pos_1h_post, [])
    assert clk_1h["strongest_period"] == "1h_boundary"
    assert clk_1h["boundary_hit_rate"] == 1.0
    assert clk_1h["boundary_lift"] == pytest.approx(24.0, abs=0.1)  # 1.0 / (150/3600) = 24.0
    assert clk_1h["boundary_p_value"] < 1e-3
    assert clk_1h["boundary_distinct_boundaries"] == 12
    assert clk_1h["clock_score"] > 0.5

    # 2. Verify asymmetry on 1h: -45s BEFORE :00 is outside [-30s, +120s] -> NOT a hit!
    pos_1h_pre_miss = [
        _make_pos(f"h1m_{k}", "AAAUSDT", t0 + (k * 3 + 1) * h_ms - 45_000, t0 + (k * 3 + 2) * h_ms)
        for k in range(12)
    ]
    clk_pre_miss = _clock_regularity_forensics(pos_1h_pre_miss, [])
    assert clk_pre_miss["boundary_rates"]["1h_boundary"] == 0.0
    assert clk_pre_miss["strongest_period"] is None

    # 3. Asymmetric 4h boundary [-60s, +120s] catches both -45s and +90s after 4h boundaries
    pos_4h = [
        _make_pos(
            f"h4_{k}",
            "AAAUSDT",
            t0 + (k * 4 + 4) * h_ms + (-45_000 if k % 2 == 0 else 90_000),
            t0 + (k * 4 + 5) * h_ms,
        )
        for k in range(12)
    ]
    clk_4h = _clock_regularity_forensics(pos_4h, [])
    assert clk_4h["strongest_period"] == "4h_boundary"
    assert clk_4h["boundary_hit_rate"] == 1.0
    assert clk_4h["boundary_lift"] == pytest.approx(80.0, abs=0.1)  # 1.0 / (180/14400) = 80.0
    assert clk_4h["boundary_distinct_boundaries"] == 12

    # 4. Single-boundary cluster rejection (`distinct_boundaries < 2`):
    #    5 pre-boundary (-10s) + 5 post-boundary (+40s) around the SAME 12:00:00 boundary = 1 distinct boundary!
    b_single = t0 + 12 * h_ms
    pos_single_b = [
        _make_pos(f"sb_{k}", "AAAUSDT", b_single + (-10_000 if k < 5 else 40_000) + k * 200, b_single + 600_000)
        for k in range(10)
    ]
    clk_sb = _clock_regularity_forensics(pos_single_b, [])
    assert clk_sb["strongest_period"] is None
    assert clk_sb["boundary_distinct_boundaries"] == 0

    # 5. Binomial p-value guard: 3/8 hits on 1h (rate=0.375 >= 0.35, lift=9.0 >= 4.0, distinct=3 >= 2) has p=0.00338 >= 1e-3 -> REJECTED!
    #    4/8 hits on 1h across 4 distinct hours has p=0.000178 < 1e-3 -> ACCEPTED!
    #    Non-hit trades use off-grid offset (+27m17s) so 1m/5m/15m boundaries are not triggered.
    pos_3of8 = [
        _make_pos(f"b3_{k}", "AAAUSDT", t0 + (k * 3 + 1) * h_ms + (60_000 if k < 3 else 1_637_000), t0 + (k * 3 + 2) * h_ms)
        for k in range(8)
    ]
    clk_3of8 = _clock_regularity_forensics(pos_3of8, [])
    assert clk_3of8["boundary_rates"]["1h_boundary"] == pytest.approx(0.375)
    assert clk_3of8["strongest_period"] is None

    pos_4of8 = [
        _make_pos(f"b4_{k}", "AAAUSDT", t0 + (k * 3 + 1) * h_ms + (60_000 if k < 4 else 1_637_000), t0 + (k * 3 + 2) * h_ms)
        for k in range(8)
    ]
    clk_4of8 = _clock_regularity_forensics(pos_4of8, [])
    assert clk_4of8["strongest_period"] == "1h_boundary"
    assert clk_4of8["boundary_p_value"] < 1e-3
    assert clk_4of8["boundary_distinct_boundaries"] == 4


# ---------------------------------------------------------------------------
# G-06: Post-Slice Reconciliation Counts in ingest/__init__.py
# ---------------------------------------------------------------------------


def test_g06_post_slice_reconcile_summary_counts_and_shallow_copy() -> None:
    t0 = 1_735_689_600_000
    h_ms = 3_600_000

    def _fill(fid: str, ts: int, side: str, qty: float) -> CanonicalFill:
        return CanonicalFill(
            canonical_fill_id=fid,
            venue="binance_copy",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="AAAUSDT",
            canonical_symbol="AAAUSDT",
            event_type="TRADE",
            side=side,
            order_type="MARKET",
            timestamp_ms=ts,
            qty=qty,
            price=100.0,
            notional_quote=qty * 100.0,
            liquidity_role="TAKER",
            position_effect="OPEN" if side == "BUY" else "CLOSE",
        )

    # Era 1 (< since): p1 (covered, full, mid_position_truncated_open), p2 (covered, residual), p3 (uncovered)
    p1 = _make_pos(
        "rt_pre_full",
        "AAAUSDT",
        t0 + 1 * h_ms,
        t0 + 2 * h_ms,
        qty=10.0,
        entry_mode="IMMEDIATE_MARKET",
        reconciled_fills=[_fill("f1e", t0 + 1 * h_ms, "BUY", 10.0), _fill("f1x", t0 + 2 * h_ms, "SELL", 10.0)],
        flags=["mid_position_truncated_open"],
    )
    p2 = _make_pos(
        "rt_pre_res",
        "AAAUSDT",
        t0 + 3 * h_ms,
        t0 + 4 * h_ms,
        qty=10.0,
        entry_mode="IMMEDIATE_MARKET",
        reconciled_fills=[_fill("f2e", t0 + 3 * h_ms, "BUY", 6.0), _fill("f2x", t0 + 4 * h_ms, "SELL", 10.0)],
        flags=["partial_order_reconciliation"],
    )
    p3 = _make_pos("rt_pre_unc", "AAAUSDT", t0 + 5 * h_ms, t0 + 6 * h_ms, qty=10.0, entry_mode="UNCOVERED")

    # Era 2 (>= since): p4 (covered, full), p5 (covered, residual), p6 (uncovered)
    since_ms = t0 + 10 * h_ms
    p4 = _make_pos(
        "rt_post_full",
        "AAAUSDT",
        t0 + 11 * h_ms,
        t0 + 12 * h_ms,
        qty=10.0,
        entry_mode="IMMEDIATE_MARKET",
        reconciled_fills=[_fill("f4e", t0 + 11 * h_ms, "BUY", 10.0), _fill("f4x", t0 + 12 * h_ms, "SELL", 10.0)],
    )
    p5 = _make_pos(
        "rt_post_res",
        "AAAUSDT",
        t0 + 13 * h_ms,
        t0 + 14 * h_ms,
        qty=10.0,
        entry_mode="IMMEDIATE_MARKET",
        reconciled_fills=[_fill("f5e", t0 + 13 * h_ms, "BUY", 7.0), _fill("f5x", t0 + 14 * h_ms, "SELL", 10.0)],
        flags=["partial_order_reconciliation"],
    )
    p6 = _make_pos("rt_post_unc", "AAAUSDT", t0 + 15 * h_ms, t0 + 16 * h_ms, qty=10.0, entry_mode="UNCOVERED")

    orig_rec = {
        "total_positions": 6,
        "covered_positions": 4,
        "uncovered_positions": 2,
        "fully_reconciled_positions": 2,
        "positions_count": 6,
        "mid_position_truncated_books": 1,
        "residuals_count": 2,
        "residuals": [
            {"round_trip_id": "rt_pre_res", "symbol": "AAAUSDT", "entry_gap": 4.0},
            {"round_trip_id": "rt_post_res", "symbol": "AAAUSDT", "entry_gap": 3.0},
        ],
        "orders_truncated": True,
        "orders_expected_total": 999,
    }
    bundle = LedgerBundle(
        name="slice_rec",
        venue="binance_copy",
        account_id="acc",
        source_path=".",
        source_sha256="sha",
        positions=[p1, p2, p3, p4, p5, p6],
        metadata={"reconcile_summary": orig_rec},
    )

    slice_ledger_bundle(bundle, since_ms=since_ms)
    new_rec = bundle.metadata["reconcile_summary"]

    # Shallow copy preserved original dict untouched!
    assert new_rec is not orig_rec
    assert orig_rec["total_positions"] == 6
    assert orig_rec["residuals_count"] == 2

    # Post-slice counts accurately recomputed
    assert new_rec["total_positions"] == 3
    assert new_rec["positions_count"] == 3
    assert new_rec["covered_positions"] == 2
    assert new_rec["uncovered_positions"] == 1
    assert new_rec["fully_reconciled_positions"] == 1
    assert new_rec["mid_position_truncated_books"] == 0
    assert new_rec["residuals_count"] == 1
    assert [r["round_trip_id"] for r in new_rec["residuals"]] == ["rt_post_res"]
    # Venue fields preserved
    assert new_rec["orders_truncated"] is True
    assert new_rec["orders_expected_total"] == 999


# ---------------------------------------------------------------------------
# G-07: RFC-LATTICE-ZERO-STEP-07 Float-Dust Fix & botness.py Defense-in-Depth
# ---------------------------------------------------------------------------


def _make_ladder_pos(idx: int, t0: int, prices: list[float]) -> CanonicalPosition:
    fills = [
        CanonicalFill(
            canonical_fill_id=make_canonical_id("lad", idx, j),
            venue="test",
            account_id="acc",
            asset_class="crypto_perp",
            raw_symbol="AAAUSDT",
            canonical_symbol="AAAUSDT",
            event_type="TRADE",
            side="BUY",
            order_type="LIMIT",
            timestamp_ms=t0 + idx * 3_600_000 + j * 1_000,
            order_time_ms=t0 + idx * 3_600_000 - 30_000,
            qty=1.0,
            price=px,
            notional_quote=px,
            liquidity_role="MAKER",
            native_order_id=f"oid_{idx}_{j}",
            position_effect="OPEN",
            seq_tiebreaker=j,
        )
        for j, px in enumerate(prices)
    ]
    return _make_pos(
        f"lp_{idx}",
        "AAAUSDT",
        t0 + idx * 3_600_000,
        t0 + idx * 3_600_000 + 600_000,
        qty=float(len(prices)),
        entry_px=float(np.mean(prices)),
        exit_px=float(np.mean(prices)) * 1.01,
        entry_mode="PASSIVE_LIMIT",
        reconciled_fills=fills,
    )


def test_g07_lattice_float_dust_rejection_and_botness_defense_in_depth() -> None:
    t0 = 1_735_689_600_000

    # 1. Float-dust VWAP differences (`7.2e-9` relative) collapse within <= 1e-5 -> ZERO lattice batches!
    dust_positions = [
        _make_ladder_pos(k, t0, [100.0, 100.0 * (1.0 + 7.2e-9), 100.0 * (1.0 + 1.44e-8)])
        for k in range(5)
    ]
    lad_dust = _ladder_and_tick_forensics(dust_positions)
    assert lad_dust["multi_rung_batches"] == 0
    assert lad_dust["testable_3plus_batches"] == 0
    assert lad_dust["geometric_exact"] == 0
    assert lad_dust["arithmetic_exact"] == 0
    assert lad_dust["lattice_conformity_ratio"] == 0.0
    assert lad_dust["median_step_pct"] is None

    # 2. Sub-0.5-bps micro-spacing (`2e-5` = 0.2 bps > 1e-5 collapse, < 5e-5 non-degenerate floor) -> irregular!
    micro_positions = [_make_ladder_pos(k, t0, [100.0, 100.002, 100.004]) for k in range(4)]
    lad_micro = _ladder_and_tick_forensics(micro_positions)
    assert lad_micro["arithmetic_exact"] == 0
    assert lad_micro["geometric_exact"] == 0
    assert lad_micro["irregular"] == 4
    assert lad_micro["lattice_conformity_ratio"] == 0.0
    assert lad_micro["median_step_pct"] == pytest.approx(0.002, abs=1e-4)

    # 3. Removed `1e-5` absolute geometric floor: rel_diffs=[6e-5, 7e-5] (spread 1e-5 > 5% of 6.5e-5) -> irregular!
    abs_floor_positions = [_make_ladder_pos(k, t0, [100.0, 100.006, 100.013]) for k in range(3)]
    lad_abs = _ladder_and_tick_forensics(abs_floor_positions)
    assert lad_abs["geometric_exact"] == 0
    assert lad_abs["irregular"] == 3

    # 4. Genuine 3% geometric ladder STILL detected cleanly!
    geom_positions = [_make_ladder_pos(k, t0, [100.0, 103.0, 106.09, 109.2727]) for k in range(4)]
    lad_geom = _ladder_and_tick_forensics(geom_positions)
    assert lad_geom["geometric_exact"] == 4
    assert lad_geom["lattice_conformity_ratio"] == 1.0
    assert (lad_geom["median_step_pct"] or 0.0) >= 2.5

    # 5. Defense-in-depth in `botness.py`: blocks lattice Axis C + passive_wick_ladder / grid_market_making boosts when median_step_pct < 0.005!
    dummy_bundle = LedgerBundle("bot_dd", "test", "acc", ".", "sha", positions=dust_positions)

    def _mock_forensics(med_step_pct: float | None) -> dict[str, Any]:
        return {
            "headline": {
                "total_positions": 10,
                "closed_positions": 10,
                "total_fills": 30,
                "logical_orders_count": 30,
                "unique_symbols": 1,
                "long_count": 5,
                "short_count": 5,
                "net_pnl_usd": 100.0,
                "carry_pnl_share": 0.0,
                "win_rate": 0.60,
                "profit_factor": 1.1,
                "payoff_ratio": 1.0,
                "daily_sharpe_ann": 0.5,
                "median_hold_sec": 3600.0,
                "win_median_hold_sec": 3600.0,
                "loss_median_hold_sec": 3600.0,
            },
            "clock_regularity": {
                "sample_n": 10,
                "strongest_period": None,
                "boundary_lift": 1.0,
                "clock_score": 0.0,
                "tied_order_ms_share": 0.0,
                "rest_api_burst_share": 0.0,
                "same_sec_order_burst_share": 0.0,
            },
            "execution_modes": {
                "covered_positions": 10,
                "passive_limit_share": 0.20,
                "median_maker_ratio": 0.85,
                "logical_orders_per_day": 0.5,
            },
            "ladder_and_ticks": {
                "multi_rung_batches": 5,
                "testable_3plus_batches": 5,
                "lattice_conformity_ratio": 1.0,
                "median_step_pct": med_step_pct,
                "front_run_10tick_total": 0,
                "front_run_10tick_rate": 0.0,
            },
            "sizing_law": {
                "sample_n": 10,
                "dominant_sizing_law": "variable_or_volatility_scaled",
                "discrete_tier_coverage": 0.0,
                "notional_cv": 0.8,
            },
            "exit_slicing": {"positions_with_3plus_equal_market_clips": 0, "div10_twap_matches": 0},
            "sibling_sync": {"available": False},
            "concurrency_and_exposure": {"simultaneous_long_short_rate": 0.0, "peak_concurrent_positions": 1},
            "portfolio_waves": {},
            "reconciliation": {},
            "platform_summary": {},
        }

    bot_blocked = score_botness_and_archetype(
        dummy_bundle, _mock_forensics(0.001), {"markout_table": []}, {"entry_alpha": {}, "sizing_alpha": {}}
    )
    assert bot_blocked["evidence_breakdown"]["lattice_and_tick_precision"] == 0.0
    assert bot_blocked["verdict"] == "DISCRETIONARY_NO_BOT_FINGERPRINT"

    bot_none = score_botness_and_archetype(
        dummy_bundle, _mock_forensics(None), {"markout_table": []}, {"entry_alpha": {}, "sizing_alpha": {}}
    )
    assert bot_none["evidence_breakdown"]["lattice_and_tick_precision"] == 0.0

    bot_valid = score_botness_and_archetype(
        dummy_bundle, _mock_forensics(0.01), {"markout_table": []}, {"entry_alpha": {}, "sizing_alpha": {}}
    )
    assert bot_valid["evidence_breakdown"]["lattice_and_tick_precision"] == 16.0


# ---------------------------------------------------------------------------
# G-08: Version Consistency & SKILL.md Byte Budget
# ---------------------------------------------------------------------------


def test_g08_version_consistency_and_skill_budget() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ver = rea_quant.__version__
    parts = tuple(int(x) for x in ver.split(".")[:2])
    assert parts >= (0, 5), f"Expected version >= 0.5.0, got {ver!r}"

    pyproject_txt = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{ver}"' in pyproject_txt

    skill_path = repo_root / "skills" / "rea-quant" / "SKILL.md"
    skill_bytes = skill_path.read_bytes()
    assert len(skill_bytes) < 8192, f"SKILL.md exceeded 8192 bytes: {len(skill_bytes)}"
    assert f'version: "{ver}"' in skill_bytes.decode("utf-8")

    for rel in (
        ".claude-plugin/plugin.json",
        ".cursor-plugin/plugin.json",
        ".codex-plugin/plugin.json",
    ):
        doc = json.loads((repo_root / rel).read_text(encoding="utf-8"))
        assert doc["version"] == ver, f"{rel} version mismatch: {doc['version']!r}"
