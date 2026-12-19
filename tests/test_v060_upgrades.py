"""v0.6.0 Upgrade Tests: Spec/Text Mode (`source_mode: text_spec`), 4-Color Gate, & Zero-Lookahead Primitives."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rea_quant.cli import main as cli_main
from rea_quant.protocol import validate_strategy_package, write_text_spec_package
from rea_quant.reverse.kernels import (
    CTA_ENTRY_PRIMITIVES,
    CTA_EXIT_PRIMITIVES,
    build_kernel_symbol_features,
    compute_cta_exit_signals,
    compute_cta_primitive_signals,
    compute_wilder_rsi,
    validate_entry_filters,
)
from rea_quant.reverse.kernels.asymmetric_cta import run_asymmetric_cta_kernel
from rea_quant.reverse.kernels.cross_sectional import (
    compute_causal_xs_factor_panel,
    run_cross_sectional_kernel,
)
from rea_quant.reverse.kernels.spread_and_carry import (
    compute_causal_funding_carry_signal,
    compute_causal_pairs_spread_series,
    run_funding_carry_kernel,
    run_pairs_spread_kernel,
)
from rea_quant.reverse.replicate import ReplicationGovernanceError, run_replication
from rea_quant.reverse.stats_lockbox import validate_lockbox_freeze_governance


def _make_ohlcv_df(
    start_ms: int,
    n_bars: int,
    bar_ms: int = 86_400_000,
    closes: np.ndarray | None = None,
    base_px: float = 100.0,
    spread_pct: float = 0.005,
    funding_rate: np.ndarray | float = 0.0,
    volume: float = 1_000.0,
) -> pd.DataFrame:
    ts = start_ms + np.arange(n_bars, dtype=np.int64) * bar_ms
    if closes is None:
        closes = np.full(n_bars, base_px, dtype=float)
    c = np.asarray(closes, dtype=float)
    o = np.empty_like(c)
    o[0] = c[0]
    o[1:] = c[:-1]
    h = np.maximum(o, c) * (1.0 + spread_pct)
    l = np.minimum(o, c) * (1.0 - spread_pct)
    fr = (
        np.asarray(funding_rate, dtype=float)
        if isinstance(funding_rate, np.ndarray)
        else np.full(n_bars, float(funding_rate), dtype=float)
    )
    return pd.DataFrame(
        {
            "ts_ms": ts,
            "open": o,
            "high": h,
            "low": l,
            "close": c,
            "volume": np.full(n_bars, volume, dtype=float),
            "quote_volume": c * volume,
            "funding_rate": fr,
        }
    )


# ---------------------------------------------------------------------------
# 1. RSI Reversion & RSI Momentum + Causal Exits (Anti-Lookahead Mutation Canaries)
# ---------------------------------------------------------------------------


def test_v060_rsi_reversion_and_momentum_causality_and_validation() -> None:
    for prim in ("rsi_reversion", "rsi_momentum", "bollinger_breakout", "bollinger_reversion", "tsmom"):
        assert prim in CTA_ENTRY_PRIMITIVES
    for ep in ("none", "ma_exit", "ema_cross_exit", "signal_flip"):
        assert ep in CTA_EXIT_PRIMITIVES

    t0 = 1_735_689_600_000
    n = 260
    # Upward trend with sharp periodic 2-bar pullbacks so RSI(2) dips below 5 while close > SMA(50)
    x = np.arange(n, dtype=float)
    closes = 100.0 + 0.4 * x + 6.0 * np.sin(x * 0.45)
    for dip_i in (90, 140, 190):
        closes[dip_i] = closes[dip_i - 1] * 0.94
        closes[dip_i + 1] = closes[dip_i] * 0.94
        closes[dip_i + 2] = closes[dip_i - 1] * 1.03
    df = _make_ohlcv_df(t0, n, closes=closes)

    # Validation guards
    with pytest.raises(ValueError):
        compute_cta_primitive_signals(df, entry_primitive="rsi_reversion", rsi_period=1)
    with pytest.raises(ValueError):
        compute_cta_primitive_signals(df, entry_primitive="rsi_reversion", rsi_period=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_cta_primitive_signals(df, entry_primitive="rsi_reversion", rsi_long_threshold=105.0)
    with pytest.raises(ValueError):
        compute_cta_primitive_signals(df, entry_primitive="rsi_momentum", rsi_signal_span=1)

    # 1a. Connors RSI(2) + SMA(50) trend filter
    sig_l, sig_s, _, _ = compute_cta_primitive_signals(
        df,
        entry_primitive="rsi_reversion",
        rsi_period=2,
        rsi_long_threshold=10.0,
        rsi_short_threshold=90.0,
        trend_ma_period=50,
        trend_ma_type="sma",
    )
    assert not sig_l[:51].any()
    assert sig_l.any()
    t_hit = int(np.flatnonzero(sig_l)[0])

    # Mutation canary: mutating bar >= t_hit MUST NOT change sig_l[:t_hit + 1]
    df_fut = df.copy()
    df_fut.loc[t_hit:, ["open", "high", "low", "close"]] *= 2.5
    sig_l_fut, sig_s_fut, _, _ = compute_cta_primitive_signals(
        df_fut,
        entry_primitive="rsi_reversion",
        rsi_period=2,
        rsi_long_threshold=10.0,
        rsi_short_threshold=90.0,
        trend_ma_period=50,
        trend_ma_type="sma",
    )
    assert np.array_equal(sig_l[: t_hit + 1], sig_l_fut[: t_hit + 1])
    assert np.array_equal(sig_s[: t_hit + 1], sig_s_fut[: t_hit + 1])

    # Mutating bar t_hit - 1 MUST alter sig_l[t_hit]
    df_prev = df.copy()
    df_prev.loc[t_hit - 1, ["open", "high", "low", "close"]] *= 1.8
    sig_l_prev, _, _, _ = compute_cta_primitive_signals(
        df_prev,
        entry_primitive="rsi_reversion",
        rsi_period=2,
        rsi_long_threshold=10.0,
        rsi_short_threshold=90.0,
        trend_ma_period=50,
        trend_ma_type="sma",
    )
    assert bool(sig_l_prev[t_hit]) is False

    # 1b. RSI(14) momentum RSI-EMA crossover + ema_cross_exit mutation canary
    sig_ml, sig_ms, _, _ = compute_cta_primitive_signals(
        df,
        entry_primitive="rsi_momentum",
        rsi_period=14,
        rsi_signal_span=9,
        rsi_mid=50.0,
        trend_ma_period=50,
        trend_ma_type="ema",
    )
    assert sig_ml.any()
    t_m = int(np.flatnonzero(sig_ml)[0])
    df_mfut = df.copy()
    df_mfut.loc[t_m:, ["open", "high", "low", "close"]] *= 0.4
    sig_ml_fut, _, _, _ = compute_cta_primitive_signals(
        df_mfut,
        entry_primitive="rsi_momentum",
        rsi_period=14,
        rsi_signal_span=9,
        rsi_mid=50.0,
        trend_ma_period=50,
        trend_ma_type="ema",
    )
    assert np.array_equal(sig_ml[: t_m + 1], sig_ml_fut[: t_m + 1])

    # 1c. End-to-end asymmetric_cta with Connors RSI(2) + SMA(5) reversion exit
    res = run_asymmetric_cta_kernel(
        {"BTCUSDT": df},
        params={
            "entry_primitive": "rsi_reversion",
            "rsi_period": 2,
            "rsi_long_threshold": 10.0,
            "trend_ma_period": 50,
            "trend_ma_type": "sma",
            "exit_primitive": "ma_exit",
            "exit_ma_period": 5,
            "exit_ma_type": "sma",
            "exit_ma_mode": "reversion",
            "directions": ["LONG"],
            "init_sl_atr": None,
            "init_sl_pct": 25.0,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "sizing_mode": "equal_notional",
            "fixed_notional_pct": 50.0,
            "cooldown_bars": 0,
        },
    )
    assert res["headline"]["trades_count"] >= 2
    assert any(t["exit_reason"] == "signal_exit" for t in res["sim_trades"])


# ---------------------------------------------------------------------------
# 2. Bollinger Breakout/Reversion + Extra Causal Filter Features
# ---------------------------------------------------------------------------


def test_v060_bollinger_and_extra_filter_features_causality() -> None:
    t0 = 1_735_689_600_000
    n = 260
    x = np.arange(n, dtype=float)
    closes = 100.0 + 0.25 * x + 10.0 * np.sin(x * 0.22)
    df = _make_ohlcv_df(t0, n, closes=closes)

    # Bollinger breakout (1.0 sigma + SMA50) + SMA20 midband trend exit
    sig_l, sig_s, _, _ = compute_cta_primitive_signals(
        df,
        entry_primitive="bollinger_breakout",
        bb_period=20,
        bb_std=1.0,
        bb_ddof=0,
        trend_ma_period=50,
        trend_ma_type="sma",
    )
    assert sig_l.any()
    t_bb = int(np.flatnonzero(sig_l)[0])
    df_fut = df.copy()
    df_fut.loc[t_bb:, ["open", "high", "low", "close"]] *= 0.3
    sig_l_fut, _, _, _ = compute_cta_primitive_signals(
        df_fut,
        entry_primitive="bollinger_breakout",
        bb_period=20,
        bb_std=1.0,
        bb_ddof=0,
        trend_ma_period=50,
        trend_ma_type="sma",
    )
    assert np.array_equal(sig_l[: t_bb + 1], sig_l_fut[: t_bb + 1])

    # Bollinger reversion cross-back
    sig_rl, sig_rs, _, _ = compute_cta_primitive_signals(
        df,
        entry_primitive="bollinger_reversion",
        bb_period=20,
        bb_std=1.5,
        bb_cross_back=True,
    )
    assert sig_rl.any() or sig_rs.any()

    # Exit signal mutation canary (`ma_exit` trend mode)
    ex_l, ex_s = compute_cta_exit_signals(df, exit_primitive="ma_exit", exit_ma_period=20, exit_ma_mode="trend")
    t_ex = int(np.flatnonzero(ex_l)[0])
    df_ex_fut = df.copy()
    df_ex_fut.loc[t_ex:, ["open", "high", "low", "close"]] *= 5.0
    ex_l_fut, _ = compute_cta_exit_signals(df_ex_fut, exit_primitive="ma_exit", exit_ma_period=20, exit_ma_mode="trend")
    assert np.array_equal(ex_l[: t_ex + 1], ex_l_fut[: t_ex + 1])

    # Extra whitelisted causal filter features
    validated = validate_entry_filters(
        [
            {"feature": "rsi_2", "op": "<=", "threshold": 15.0, "direction": "LONG"},
            {"feature": "rsi_14", "op": ">=", "threshold": 40.0, "direction": "LONG"},
            {"feature": "dist_sma200_pct", "op": ">", "threshold": 0.0, "direction": "LONG"},
            {"feature": "bb_zscore_20", "op": ">=", "threshold": -2.0, "direction": "BOTH"},
        ]
    )
    assert len(validated) == 4
    feats = build_kernel_symbol_features(df, "BTCUSDT", None, [], {}, [])
    df_mut = df.copy()
    df_mut.loc[220:, ["open", "high", "low", "close"]] *= 4.0
    feats_mut = build_kernel_symbol_features(df_mut, "BTCUSDT", None, [], {}, [])
    for col in ("rsi_2", "rsi_14", "dist_sma200_pct", "dist_ema200_pct", "bb_zscore_20"):
        assert np.allclose(
            feats[col].iloc[:221].to_numpy(dtype=float),
            feats_mut[col].iloc[:221].to_numpy(dtype=float),
            equal_nan=True,
        )

    # Zero-loss flat price RSI edge case -> 50.0 (never NaN)
    flat = pd.Series(np.full(20, 100.0))
    rsi_flat = compute_wilder_rsi(flat, 14)
    assert float(rsi_flat.iloc[-1]) == 50.0


# ---------------------------------------------------------------------------
# 3. TSMOM + Volatility-Targeted Sizing + Signal-Flip Exit (Long-or-Cash & Bidirectional)
# ---------------------------------------------------------------------------


def test_v060_tsmom_vol_target_and_signal_flip_causality() -> None:
    t0 = 1_735_689_600_000
    n = 220
    # 110 bars strong uptrend, then 110 bars strong downtrend
    up = 100.0 * np.exp(np.linspace(0.0, 0.8, 110))
    dn = up[-1] * np.exp(np.linspace(0.0, -0.7, 110))
    closes = np.concatenate([up, dn])
    df_lo = _make_ohlcv_df(t0, n, closes=closes, spread_pct=0.002)
    # Second asset with high crypto-like daily volatility (~95% ann. > 40% target) -> vol_target scales down!
    rng = np.random.default_rng(7)
    log_noise = rng.normal(0.0, 0.05, size=n)
    noisy_closes = closes * np.exp(log_noise)
    noisy_closes = np.maximum(noisy_closes, 1.0)
    df_hi_vol = _make_ohlcv_df(t0, n, closes=noisy_closes, spread_pct=0.002)

    # Long-or-Cash TSMOM must enter during uptrend and exit to cash on signal flip!
    res_loc = run_asymmetric_cta_kernel(
        {"BTCUSDT": df_lo},
        params={
            "entry_primitive": "tsmom",
            "tsmom_lookback": 30,
            "rebalance_every_bars": 15,
            "exit_primitive": "signal_flip",
            "directions": ["LONG"],
            "sizing_mode": "vol_target",
            "target_ann_vol_pct": 40.0,
            "vol_lookback_bars": 30,
            "max_position_notional_pct": 100.0,
            "max_concurrent_positions": 1,
            "init_sl_atr": None,
            "init_sl_pct": 50.0,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "cooldown_bars": 0,
        },
    )
    assert res_loc["headline"]["trades_count"] >= 1
    assert all(t["direction"] == "LONG" for t in res_loc["sim_trades"])
    assert any(t["exit_reason"] == "signal_exit" for t in res_loc["sim_trades"])

    # Bidirectional TSMOM with cooldown_bars=0 flips LONG -> SHORT on same rebalance bar!
    res_ls = run_asymmetric_cta_kernel(
        {"BTCUSDT": df_lo},
        params={
            "entry_primitive": "tsmom",
            "tsmom_lookback": 30,
            "rebalance_every_bars": 15,
            "exit_primitive": "signal_flip",
            "directions": ["LONG", "SHORT"],
            "sizing_mode": "vol_target",
            "target_ann_vol_pct": 40.0,
            "vol_lookback_bars": 30,
            "max_position_notional_pct": 100.0,
            "max_concurrent_positions": 1,
            "init_sl_atr": None,
            "init_sl_pct": 50.0,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "cooldown_bars": 0,
        },
    )
    dirs = {t["direction"] for t in res_ls["sim_trades"]}
    assert dirs == {"LONG", "SHORT"}

    # Vol-target sizing invariance canary: mutating bar t_entry close MUST NOT alter bar t_entry notional
    first_t_ms = int(res_loc["sim_trades"][0]["open_ts_ms"])
    first_ntl = float(res_loc["sim_trades"][0]["notional_usd"])
    entry_idx = int(np.flatnonzero(df_lo["ts_ms"].to_numpy() == first_t_ms)[0])
    df_mut = df_lo.copy()
    df_mut.loc[entry_idx, "close"] *= 1.15
    df_mut.loc[entry_idx, "high"] = max(float(df_mut.loc[entry_idx, "high"]), float(df_mut.loc[entry_idx, "close"]))
    res_mut = run_asymmetric_cta_kernel(
        {"BTCUSDT": df_mut},
        params={
            "entry_primitive": "tsmom",
            "tsmom_lookback": 30,
            "rebalance_every_bars": 15,
            "exit_primitive": "signal_flip",
            "directions": ["LONG"],
            "sizing_mode": "vol_target",
            "target_ann_vol_pct": 40.0,
            "vol_lookback_bars": 30,
            "max_position_notional_pct": 100.0,
            "max_concurrent_positions": 1,
            "init_sl_atr": None,
            "init_sl_pct": 50.0,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "cooldown_bars": 0,
        },
    )
    assert math.isclose(float(res_mut["sim_trades"][0]["notional_usd"]), first_ntl, rel_tol=1e-6)

    # Higher vol asset gets strictly smaller initial notional under vol_target
    res_hi = run_asymmetric_cta_kernel(
        {"ALTUSDT": df_hi_vol},
        params={
            "entry_primitive": "tsmom",
            "tsmom_lookback": 30,
            "rebalance_every_bars": 15,
            "exit_primitive": "signal_flip",
            "directions": ["LONG"],
            "sizing_mode": "vol_target",
            "target_ann_vol_pct": 40.0,
            "vol_lookback_bars": 30,
            "max_position_notional_pct": 100.0,
            "max_concurrent_positions": 1,
            "init_sl_atr": None,
            "init_sl_pct": 50.0,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "cooldown_bars": 0,
        },
    )
    assert res_hi["sim_trades"]
    hi_ntl = float(res_hi["sim_trades"][0]["notional_usd"])
    assert 0.0 < hi_ntl < first_ntl  # Strictly scaled down below cap by realized vol > 40%
    hi_t_ms = int(res_hi["sim_trades"][0]["open_ts_ms"])
    hi_idx = int(np.flatnonzero(df_hi_vol["ts_ms"].to_numpy() == hi_t_ms)[0])
    df_hi_mut = df_hi_vol.copy()
    df_hi_mut.loc[hi_idx, "close"] *= 1.4
    df_hi_mut.loc[hi_idx, "high"] = max(float(df_hi_mut.loc[hi_idx, "high"]), float(df_hi_mut.loc[hi_idx, "close"]))
    res_hi_mut = run_asymmetric_cta_kernel(
        {"ALTUSDT": df_hi_mut},
        params={
            "entry_primitive": "tsmom",
            "tsmom_lookback": 30,
            "rebalance_every_bars": 15,
            "exit_primitive": "signal_flip",
            "directions": ["LONG"],
            "sizing_mode": "vol_target",
            "target_ann_vol_pct": 40.0,
            "vol_lookback_bars": 30,
            "max_position_notional_pct": 100.0,
            "max_concurrent_positions": 1,
            "init_sl_atr": None,
            "init_sl_pct": 50.0,
            "use_convex_trail": False,
            "enable_pyramiding": False,
            "cooldown_bars": 0,
        },
    )
    assert math.isclose(float(res_hi_mut["sim_trades"][0]["notional_usd"]), hi_ntl, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 4. Cross-Sectional `ret_20d` Dual Momentum Cash Filter & `funding_carry_7d`
# ---------------------------------------------------------------------------


def test_v060_xs_dual_momentum_cash_filter_and_funding_carry_7d() -> None:
    t0 = 1_735_689_600_000
    n = 90
    # First 45 days rising (ETH > BTC), last 45 days both crashing (< 0 -> cash!)
    btc_c = np.concatenate([np.linspace(100.0, 120.0, 45), np.linspace(119.0, 70.0, 45)])
    eth_c = np.concatenate([np.linspace(100.0, 150.0, 45), np.linspace(148.0, 60.0, 45)])
    sol_c = np.linspace(100.0, 300.0, n)  # Excluded by explicit tradable_symbols!

    mkt = {
        "BTCUSDT": _make_ohlcv_df(t0, n, closes=btc_c, funding_rate=0.0001),
        "ETHUSDT": _make_ohlcv_df(t0, n, closes=eth_c, funding_rate=0.0005),
        "SOLUSDT": _make_ohlcv_df(t0, n, closes=sol_c, funding_rate=-0.0003),
    }

    res_dm = run_cross_sectional_kernel(
        mkt,
        params={
            "factor": "ret_20d",
            "top_k_long": 1,
            "hysteresis_buffer": 0,
            "min_long_score": 0.0,
            "tradable_symbols": ["BTCUSDT", "ETHUSDT"],
            "min_history_bars": 25,
            "rebalance_interval_hours": 24,
        },
        mode="long_only",
    )
    traded = {t["symbol"] for t in res_dm["sim_trades"]}
    assert "SOLUSDT" not in traded
    assert "ETHUSDT" in traded
    # During late crash when both BTC & ETH 20d return < 0, portfolio must sit in cash!
    last_days = list(res_dm["daily_holdings"].values())[-10:]
    assert all(not d["active"] for d in last_days)

    # Weekly funding_carry_7d factor ranks lowest-funding SOLUSDT > BTCUSDT > ETHUSDT
    res_fc7 = run_cross_sectional_kernel(
        mkt,
        params={
            "factor": "funding_carry_7d",
            "top_k_long": 1,
            "top_k_short": 1,
            "hysteresis_buffer": 0,
            "min_history_bars": 10,
            "rebalance_interval_hours": 168,
        },
        mode="long_short_neutral",
    )
    active_days = [d for d in res_fc7["daily_holdings"].values() if d["active"]]
    assert active_days
    assert active_days[-1]["longs"] == ["SOLUSDT"]
    assert active_days[-1]["shorts"] == ["ETHUSDT"]


# ---------------------------------------------------------------------------
# 5. Dual-Coin Pairs Spread Kernel (Anti-Lookahead + Atomic Stop + Ratio Rotation)
# ---------------------------------------------------------------------------


def test_v060_pairs_spread_causality_and_accounting() -> None:
    t0 = 1_735_689_600_000
    n = 300
    x = np.arange(n, dtype=float)
    base = 100.0 * np.exp(0.0005 * x)
    # Oscillating cointegrated spread around base
    spread_osc = 0.08 * np.sin(x * 0.25)
    pa = base * np.exp(spread_osc)
    pb = base

    # 5a. Strict causal mutation canary for ALL 3 hedge modes
    for hm in ("rolling_ols", "log_ratio", "ratio"):
        z_lag, beta_lag = compute_causal_pairs_spread_series(
            pd.Series(pa), pd.Series(pb), hedge_mode=hm, beta_window=60, z_window=20
        )
        t_check = 180
        assert np.isfinite(z_lag[t_check])
        pa_fut = pa.copy()
        pb_fut = pb.copy()
        pa_fut[t_check:] *= 3.0
        pb_fut[t_check:] *= 0.4
        z_fut, beta_fut = compute_causal_pairs_spread_series(
            pd.Series(pa_fut), pd.Series(pb_fut), hedge_mode=hm, beta_window=60, z_window=20
        )
        assert np.allclose(z_lag[: t_check + 1], z_fut[: t_check + 1], equal_nan=True)
        assert np.allclose(beta_lag[: t_check + 1], beta_fut[: t_check + 1], equal_nan=True)

        # Mutating t_check - 1 MUST alter z_lag[t_check]
        pa_prev = pa.copy()
        pa_prev[t_check - 1] *= 2.0
        z_prev, _ = compute_causal_pairs_spread_series(
            pd.Series(pa_prev), pd.Series(pb), hedge_mode=hm, beta_window=60, z_window=20
        )
        assert not math.isclose(float(z_lag[t_check]), float(z_prev[t_check]), rel_tol=1e-4)

    # 5b. Market-neutral pairs spread execution
    mkt = {
        "BTCUSDT": _make_ohlcv_df(t0, n, bar_ms=3_600_000, closes=pa, spread_pct=0.002),
        "ETHUSDT": _make_ohlcv_df(t0, n, bar_ms=3_600_000, closes=pb, spread_pct=0.002),
    }
    res_mn = run_pairs_spread_kernel(
        mkt,
        params={
            "leg_a": "BTCUSDT",
            "leg_b": "ETHUSDT",
            "pair_mode": "market_neutral",
            "hedge_mode": "log_ratio",
            "z_window": 20,
            "z_entry": 1.5,
            "z_exit": 0.0,
            "z_stop": 4.0,
            "pair_stop_pct": 15.0,
        },
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert res_mn["headline"]["trades_count"] >= 4
    assert any(t["exit_reason"] == "z_mean_reversion_exit" for t in res_mn["sim_trades"])
    assert all(float(t["fee_usd"]) > 0.0 for t in res_mn["sim_trades"] if t["exit_reason"] != "end_of_window")

    # 5c. Ratio-rotation mode (long-only BTC/ETH switch)
    res_rot = run_pairs_spread_kernel(
        mkt,
        params={
            "leg_a": "BTCUSDT",
            "leg_b": "ETHUSDT",
            "pair_mode": "ratio_rotation",
            "hedge_mode": "ratio",
            "z_window": 20,
            "z_entry_long": 1.0,
            "z_entry_short": 1.5,
            "pair_stop_pct": None,
        },
    )
    assert res_rot["headline"]["trades_count"] >= 2
    assert any(t["exit_reason"] == "ratio_rotation_switch" for t in res_rot["sim_trades"])

    # 5d. Identical legs rejected
    with pytest.raises(ValueError):
        run_pairs_spread_kernel(mkt, params={"leg_a": "BTCUSDT", "leg_b": "BTCUSDT"})


# ---------------------------------------------------------------------------
# 6. Single-Venue Spot-Perp Funding Carry Kernel (Delta Neutrality + Causality)
# ---------------------------------------------------------------------------


def test_v060_funding_carry_causality_and_delta_neutrality() -> None:
    t0 = 1_735_689_600_000
    n = 240  # 10 days of 1h bars
    # Massive +80% price rally -> delta-neutral carry MUST have ZERO directional price PnL!
    closes = np.linspace(100.0, 180.0, n)
    # 8h funding settlement = +0.02% every 8 bars (~21.9% ann.)
    fr = np.zeros(n, dtype=float)
    fr[7::8] = 0.0002

    # 6a. Causal funding signal mutation canary
    ann_lag = compute_causal_funding_carry_signal(fr, bar_sec=3600.0, lookback_bars=24)
    t_chk = 80
    fr_fut = fr.copy()
    fr_fut[t_chk:] = -0.01
    ann_fut = compute_causal_funding_carry_signal(fr_fut, bar_sec=3600.0, lookback_bars=24)
    assert np.allclose(ann_lag[: t_chk + 1], ann_fut[: t_chk + 1], equal_nan=True)
    fr_prev = fr.copy()
    fr_prev[t_chk - 1] = -0.05
    ann_prev = compute_causal_funding_carry_signal(fr_prev, bar_sec=3600.0, lookback_bars=24)
    assert float(ann_prev[t_chk]) < float(ann_lag[t_chk])

    # 6b. Exact delta-neutral accounting (gross_price_pnl == 0, positive funding, double-leg fees)
    mkt = {"BTCUSDT": _make_ohlcv_df(t0, n, bar_ms=3_600_000, closes=closes, funding_rate=fr)}
    res = run_funding_carry_kernel(
        mkt,
        params={
            "tradable_symbols": ["BTCUSDT"],
            "lookback_bars": 24,
            "entry_ann_funding_pct": 5.0,
            "exit_ann_funding_pct": 0.0,
            "min_hold_bars": 24,
            "perp_notional_pct_equity": 0.50,
        },
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert res["headline"]["trades_count"] == 1
    assert abs(res["headline"]["gross_price_pnl_pct"]) < 1e-6  # 100% delta-neutral despite +80% rally!
    assert res["headline"]["funding_pnl_pct"] > 0.0
    assert res["headline"]["fee_drag_pct"] < 0.0  # Double-leg entry cost charged
    assert "SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED" in res["warnings"]


# ---------------------------------------------------------------------------
# 7. Spec/Text Mode Protocol, 4-Color Feasibility Gate, Claimed vs Replicated & Lockbox
# ---------------------------------------------------------------------------


def test_v060_text_spec_end_to_end_green_red_black_gates(tmp_path: Path) -> None:
    t0 = 1_735_689_600_000
    n_dev = 160
    n_full = 220
    bar_ms = 86_400_000
    x = np.arange(n_full, dtype=float)
    closes = 100.0 + 0.5 * x + 8.0 * np.sin(x * 0.25)
    df_full = _make_ohlcv_df(t0, n_full, bar_ms=bar_ms, closes=closes, spread_pct=0.003)
    df_dev = df_full.iloc[:n_dev].reset_index(drop=True)

    dev_mkt = tmp_path / "mkt_dev"
    full_mkt = tmp_path / "mkt_full"
    dev_mkt.mkdir()
    full_mkt.mkdir()
    df_dev.to_csv(dev_mkt / "BTCUSDT.csv.gz", index=False, compression="gzip")
    df_full.to_csv(full_mkt / "BTCUSDT.csv.gz", index=False, compression="gzip")

    # --- 7A. GREEN text_spec: render-spec -> check -> DEV replicate (Claimed vs Replicated) -> Lockbox -> VIRGIN_LOCKBOX ---
    green_dir = tmp_path / "green_bb_cta"
    green_spec = {
        "source_mode": "text_spec",
        "name": "btc-bb20-1sd-cta",
        "archetype": "trend_momentum_breakout",
        "timeframe": "1d",
        "universe_symbols": ["BTCUSDT"],
        "source_meta": {
            "title": "Bollinger Band 1-SD Breakout CTA",
            "source_type": "video",
            "author_or_channel": "Unbiased Trading",
            "url": "https://example.com/bb",
        },
        "feasibility": {
            "tier": "LOW_RETAIL_VIABLE",
            "traffic_light": "GREEN",
            "barrier_codes": [],
            "requires_user_confirmation": False,
            "rationale": "Deterministic 3-parameter daily OHLCV breakout with zero external feeds.",
        },
        "rule_provenance": {
            "explicit_rules": [
                "Enter LONG when Close > SMA(20) + 1.0*Std(20) and Close > SMA(50)",
                "Exit LONG when Close < SMA(20)",
            ],
            "inferred_params~": {
                "init_sl_pct~": "15.0% catastrophe stop for Hardened variant",
                "slippage_bps~": "5.0 bps",
            },
            "unresolved_gaps": ["Exact stop-loss omitted in source; Hardened adds 15% catastrophe stop."],
        },
        "claimed_performance": {
            "window": "2018-01 to 2026-04",
            "roi_pct": "+2000%",
            "cagr_pct": "44%",
            "sharpe": 1.29,
            "mdd_pct": "-26.8%",
            "win_rate": "36.5%",
            "trades_count": 661,
            "fee_assumption": "5bps taker + 10bps slip",
        },
        "kernel_params": {
            "asymmetric_cta": {
                "entry_primitive": "bollinger_breakout",
                "bb_period": 20,
                "bb_std": 1.0,
                "bb_ddof": 0,
                "trend_ma_period": 50,
                "trend_ma_type": "sma",
                "exit_primitive": "ma_exit",
                "exit_ma_period": 20,
                "exit_ma_type": "sma",
                "exit_ma_mode": "trend",
                "init_sl_atr": None,
                "init_sl_pct": 15.0,
                "use_convex_trail": False,
                "enable_pyramiding": False,
                "sizing_mode": "equal_notional",
                "fixed_notional_pct": 80.0,
                "cooldown_bars": 0,
            }
        },
        "faithful_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 99.0},
        "hardened_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 15.0},
    }
    raw_spec_path = tmp_path / "green_input.json"
    raw_spec_path.write_text(json.dumps(green_spec, indent=2), encoding="utf-8")

    rc_rs = cli_main(["render-spec", str(raw_spec_path), "-o", str(green_dir)])
    assert rc_rs == 0
    val_g = validate_strategy_package(green_dir)
    assert val_g["ok"] is True
    assert val_g["source_mode"] == "text_spec"
    assert cli_main(["check", str(green_dir)]) == 0

    rep_dev_dir = green_dir / "rep_dev"
    rc_dev = cli_main(["replicate", str(green_dir), "--market-dir", str(dev_mkt), "--eval-tag", "DEV", "-o", str(rep_dev_dir)])
    assert rc_dev == 0
    rep_doc = json.loads((rep_dev_dir / "replication_report.json").read_text(encoding="utf-8"))
    assert rep_doc["source_mode"] == "text_spec"
    assert rep_doc["claimed_vs_replicated"] is not None
    assert "Claimed (Source Text) vs. Replicated" in (rep_dev_dir / "replication_report.md").read_text(encoding="utf-8")

    # Pre-register SHA-256 Virgin Lockbox & evaluate once on forward window
    virgin_start_iso = pd.to_datetime(int(df_full["ts_ms"].iloc[n_dev]), unit="ms", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    rc_frz = cli_main(
        [
            "lockbox",
            "freeze",
            str(green_dir),
            "--spec",
            str(green_dir / "strategy_spec.json"),
            "--replication-report",
            str(rep_dev_dir / "replication_report.json"),
            "--virgin-start-utc",
            virgin_start_iso,
            "--allow-underpowered-research-freeze",
        ]
    )
    assert rc_frz == 0
    rep_vir_dir = green_dir / "rep_virgin"
    rc_vir = cli_main(
        [
            "replicate",
            str(green_dir),
            "--market-dir",
            str(full_mkt),
            "--since",
            virgin_start_iso,
            "--eval-tag",
            "VIRGIN_LOCKBOX",
            "-o",
            str(rep_vir_dir),
        ]
    )
    assert rc_vir == 0

    # --- 7B. RED text_spec (Options Vol Surface) -> check PASS, replicate BLOCKED (exit 2), lockbox freeze BLOCKED (exit 2) ---
    red_dir = tmp_path / "red_options"
    red_spec = {
        "source_mode": "text_spec",
        "name": "btc-dvol-options-regime",
        "archetype": "options_volatility_surface",
        "source_meta": {"title": "BTC DVOL Percentile Options Strategy", "source_type": "video"},
        "feasibility": {
            "tier": "HIGH_INSTITUTIONAL_BARRIER",
            "traffic_light": "RED",
            "barrier_codes": ["OPTIONS_SURFACE_DATA_BARRIER", "EXTERNAL_FEED_BARRIER"],
            "requires_user_confirmation": True,
            "rationale": "Requires Deribit full options chain bid/ask, DVOL, 25D skew, and dealer GEX feeds.",
        },
        "rule_provenance": {
            "explicit_rules": ["Sell Iron Condor when 365D DVOL IVP > 80%; buy 45-60 DTE strangle when IVP <= 20%."],
            "inferred_params~": {},
            "unresolved_gaps": ["No historical Deribit options chain bid/ask feed available on retail OHLCV."],
        },
        "claimed_performance": {"window": "2022-03 to 2026-12", "notes": "99% 1-sigma containment at IVP >= 90%"},
    }
    write_text_spec_package(red_dir, red_spec)
    assert validate_strategy_package(red_dir)["ok"] is True
    with pytest.raises(ReplicationGovernanceError, match="HIGH_INSTITUTIONAL_BARRIER|RED"):
        run_replication(red_dir, dev_mkt, out_dir=red_dir / "rep")
    assert cli_main(["replicate", str(red_dir), "--market-dir", str(dev_mkt), "-o", str(red_dir / "rep")]) == 2
    gov_red = validate_lockbox_freeze_governance(red_spec)
    assert gov_red["ok"] is False
    assert gov_red["institutional_barrier_blocked"] is True
    assert cli_main(["lockbox", "freeze", str(red_dir), "--spec", str(red_dir / "strategy_spec.json")]) == 2

    # --- 7C. BLACK text_spec (Discretionary Compendium) -> epistemic check + replicate BLOCKED + lockbox freeze BLOCKED ---
    black_dir = tmp_path / "black_discretionary"
    black_spec = {
        "source_mode": "text_spec",
        "name": "top10-discretionary-playbook",
        "archetype": "discretionary_or_unobservable",
        "source_meta": {"title": "Top 10 Crypto Traders Compendium", "source_type": "video"},
        "feasibility": {
            "tier": "REJECTED_DISCRETIONARY",
            "traffic_light": "BLACK",
            "barrier_codes": ["DISCRETIONARY_OR_UNOBSERVABLE_STRATEGY"],
            "requires_user_confirmation": True,
            "rationale": "Subjective chart phases, ICT order blocks, and news narratives lack deterministic formulas.",
        },
        "rule_provenance": {
            "explicit_rules": ["Discretionary chart patterns & event narratives (non-deterministic)."],
            "inferred_params~": {},
            "unresolved_gaps": ["No mechanical entry/exit formula; do not fabricate rules."],
        },
    }
    write_text_spec_package(black_dir, black_spec)
    assert validate_strategy_package(black_dir)["ok"] is True
    assert cli_main(["replicate", str(black_dir), "--market-dir", str(dev_mkt), "-o", str(black_dir / "rep")]) == 2
    assert cli_main(["lockbox", "freeze", str(black_dir), "--spec", str(black_dir / "strategy_spec.json")]) == 2

    # Mutating BLACK STRATEGY.md archetype to non-discretionary MUST fail `rea-quant check` (Invariant 5)!
    md_p = black_dir / "STRATEGY.md"
    md_p.write_text(
        md_p.read_text(encoding="utf-8").replace("primary_archetype: discretionary_or_unobservable", "primary_archetype: trend_momentum_breakout"),
        encoding="utf-8",
    )
    val_bad_black = validate_strategy_package(black_dir)
    assert val_bad_black["ok"] is False
    assert any("Invariant 5" in e for e in val_bad_black["errors"])

    # --- 7D. `close_confirmed` forbidden on `pairs_spread` and `funding_carry` ---
    pairs_spec = tmp_path / "pairs_spec.json"
    pairs_spec.write_text(
        json.dumps({"archetype": "pairs_spread", "kernel_params": {"pairs_spread": {"leg_a": "BTCUSDT", "leg_b": "BTCUSDT"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ReplicationGovernanceError, match="close_confirmed"):
        run_replication(pairs_spec, dev_mkt, timing="close_confirmed", out_dir=tmp_path / "p_bad")


# ---------------------------------------------------------------------------
# 8. Exact v0.6.0 Manifest Parity & SKILL.md Budget (< 8,192 bytes)
# ---------------------------------------------------------------------------


def test_v060_version_consistency_and_skill_budget() -> None:
    import rea_quant

    repo_root = Path(__file__).resolve().parent.parent
    ver = rea_quant.__version__
    assert tuple(int(x) for x in ver.split(".")[:3]) >= (0, 6, 0)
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


# ---------------------------------------------------------------------------
# 9. Deep Adversarial Regression Tests (Basis Accounting, NaN Safety, Dual-Spec, Governance)
# ---------------------------------------------------------------------------


def test_v060_funding_carry_mark_basis_causality_reconciliation_and_bankruptcy() -> None:
    t0 = 1_735_689_600_000
    bar_ms = 3_600_000
    n = 120
    ts = t0 + np.arange(n, dtype=np.int64) * bar_ms

    # 9a. Full-window warmup accuracy (zero partial-window 50% understatement)
    fr_const = np.full(40, 0.0001)  # exact 0.01%/hr = 87.6% ann
    sig = compute_causal_funding_carry_signal(fr_const, bar_sec=3600.0, lookback_bars=24)
    assert np.isnan(sig[:24]).all()
    assert math.isclose(float(sig[24]), 87.6, rel_tol=1e-6)

    # 9b. Constant 5% perp discount (`perp=95`, `mark_close=100` throughout) -> ZERO basis change -> 0.0 gross_price_pnl!
    df_const_disc = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": np.full(n, 95.0),
            "high": np.full(n, 95.5),
            "low": np.full(n, 94.5),
            "close": np.full(n, 95.0),
            "mark_close": np.full(n, 100.0),
            "volume": np.full(n, 1000.0),
            "funding_rate": np.full(n, 0.0001),
        }
    )
    res_const = run_funding_carry_kernel(
        {"BTCUSDT": df_const_disc},
        params={"lookback_bars": 8, "entry_ann_funding_pct": 1.0, "exit_ann_funding_pct": 0.0, "min_hold_bars": 8},
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert res_const["headline"]["trades_count"] == 1
    assert abs(float(res_const["headline"]["gross_price_pnl_pct"])) < 1e-6
    assert abs(float(res_const["sim_trades"][0]["gross_pnl_usd"])) < 1e-6
    assert "SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED" not in res_const["warnings"]

    # 9c. Real -5% basis loss (perp spikes 100 -> 105 while mark stays 100) then funding signal exit!
    # Loss MUST be faithfully realized (no teleportation to 0!) & reconciled penny-for-penny with daily MTM.
    perp_c = np.full(n, 100.0)
    perp_c[40:] = 105.0
    perp_o = np.concatenate([[100.0], perp_c[:-1]])
    fr = np.full(n, 0.0002)
    fr[50:] = -0.0005
    df_basis_loss = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": perp_o,
            "high": np.maximum(perp_o, perp_c),
            "low": np.minimum(perp_o, perp_c),
            "close": perp_c,
            "mark_close": np.full(n, 100.0),
            "volume": np.full(n, 1000.0),
            "funding_rate": fr,
        }
    )
    res_loss = run_funding_carry_kernel(
        {"BTCUSDT": df_basis_loss},
        params={"lookback_bars": 8, "entry_ann_funding_pct": 1.0, "exit_ann_funding_pct": 0.0, "min_hold_bars": 8},
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    t0_tr = res_loss["sim_trades"][0]
    assert t0_tr["exit_reason"] == "funding_below_exit_threshold"
    # qty = 5000/100 = 50; basis loss = 50 * ((100-100) - (105-100)) = -250.0 exact!
    assert math.isclose(float(t0_tr["gross_pnl_usd"]), -250.0, abs_tol=1e-4)
    final_mtm = float(res_loss["daily_mtm_df"]["mtm_equity"].iloc[-1])
    sum_net = sum(float(t["net_pnl_usd"]) for t in res_loss["sim_trades"])
    assert math.isclose(final_mtm, 10_000.0 + sum_net, abs_tol=1e-3)

    # 9d. Strict causality canary on `mark_close` at entry bar t: mutating `mark_close[t_entry]` MUST NOT alter entry!
    entry_ts = int(t0_tr["open_ts_ms"])
    entry_i = int((entry_ts - t0) // bar_ms)
    df_mc_mut = df_basis_loss.copy()
    df_mc_mut.loc[entry_i, "mark_close"] = 140.0  # future close of entry bar
    res_mc_mut = run_funding_carry_kernel(
        {"BTCUSDT": df_mc_mut},
        params={"lookback_bars": 8, "entry_ann_funding_pct": 1.0, "exit_ann_funding_pct": 0.0, "min_hold_bars": 8},
        taker_fee_bps=5.0,
        slippage_bps=5.0,
    )
    assert math.isclose(float(res_mc_mut["sim_trades"][0]["gross_pnl_usd"]), -250.0, abs_tol=1e-4)
    assert math.isclose(float(res_mc_mut["sim_trades"][0]["fee_usd"]), float(t0_tr["fee_usd"]), abs_tol=1e-4)

    # 9e. Bankruptcy guard: extreme negative funding wiping equity <= 0 MUST NOT open zombie positions
    fr_bk = np.full(n, 0.0005)
    fr_bk[15] = -3.0
    fr_bk[16:] = 0.0005
    df_bk = pd.DataFrame(
        {
            "ts_ms": ts,
            "open": np.full(n, 100.0),
            "high": np.full(n, 100.0),
            "low": np.full(n, 100.0),
            "close": np.full(n, 100.0),
            "volume": np.full(n, 1000.0),
            "funding_rate": fr_bk,
        }
    )
    res_bk = run_funding_carry_kernel(
        {"BTCUSDT": df_bk},
        params={"lookback_bars": 8, "entry_ann_funding_pct": 5.0, "exit_ann_funding_pct": 0.0, "min_hold_bars": 8},
    )
    assert res_bk["headline"]["trades_count"] == 1
    assert float(res_bk["daily_mtm_df"]["mtm_equity"].iloc[-1]) < 0.0


def test_v060_pairs_spread_jitter_nan_gap_asymmetric_and_ablation(tmp_path: Path) -> None:
    t0 = 1_735_689_600_000
    bar_ms = 3_600_000
    n = 200

    # 9f. IEEE-754 float jitter (~1e-14) on near-constant prices MUST yield 0 bogus finite z-scores
    pa_eps = pd.Series(100.1 + 1e-14 * np.sin(np.arange(n)))
    pb_eps = pd.Series(50.3 + 1e-14 * np.cos(np.arange(n)))
    for hm in ("rolling_ols", "log_ratio", "ratio"):
        z_eps, _ = compute_causal_pairs_spread_series(pa_eps, pb_eps, hedge_mode=hm, beta_window=60, z_window=20)
        assert not np.isfinite(z_eps).any(), f"IEEE-754 jitter produced bogus finite z-scores for {hm}"

    # 9g. NaN prices on entry bar, holding bar, and final bar MUST NEVER poison MTM equity or ROI
    x = np.arange(n, dtype=float)
    base = 100.0 * np.exp(0.0005 * x)
    pa_s = base * np.exp(0.08 * np.sin(x * 0.25))
    pb_s = base.copy()
    df_a = _make_ohlcv_df(t0, n, bar_ms=bar_ms, closes=pa_s, spread_pct=0.005)
    df_b = _make_ohlcv_df(t0, n, bar_ms=bar_ms, closes=pb_s, spread_pct=0.005)
    res_clean = run_pairs_spread_kernel(
        {"A": df_a, "B": df_b},
        params={"leg_a": "A", "leg_b": "B", "hedge_mode": "log_ratio", "z_window": 20, "z_entry": 1.2},
    )
    first_open_i = int((int(res_clean["sim_trades"][0]["open_ts_ms"]) - t0) // bar_ms)
    df_a_nan = df_a.copy()
    df_a_nan.loc[first_open_i, "open"] = np.nan
    df_a_nan.loc[first_open_i + 2, ["open", "high", "low", "close"]] = np.nan
    df_a_nan.loc[n - 1, "close"] = np.nan
    res_nan = run_pairs_spread_kernel(
        {"A": df_a_nan, "B": df_b},
        params={"leg_a": "A", "leg_b": "B", "hedge_mode": "log_ratio", "z_window": 20, "z_entry": 1.2},
    )
    assert math.isfinite(float(res_nan["headline"]["roi_pct"]))
    assert not res_nan["daily_mtm_df"]["mtm_equity"].isna().any()
    assert all(math.isfinite(float(t["net_pnl_usd"])) for t in res_nan["sim_trades"])

    # 9h. Asymmetric timestamp coverage emits PAIRS_ASYMMETRIC_TIMESTAMP_COVERAGE warning
    res_asym = run_pairs_spread_kernel(
        {"A": df_a, "B": df_b.iloc[:150].reset_index(drop=True)},
        params={"leg_a": "A", "leg_b": "B", "hedge_mode": "log_ratio", "z_window": 20, "z_entry": 1.2},
    )
    assert "PAIRS_ASYMMETRIC_TIMESTAMP_COVERAGE" in res_asym["warnings"]

    # 9i. Adverse open-gap triggers `pair_stop_gap` cleanly
    df_a_gap = df_a.copy()
    sdir = 1 if res_clean["sim_trades"][0]["direction"] == "LONG" else -1
    if sdir == 1:
        df_a_gap.loc[first_open_i + 1, "open"] *= 0.65
        df_a_gap.loc[first_open_i + 1, "low"] *= 0.60
    else:
        df_a_gap.loc[first_open_i + 1, "open"] *= 1.35
        df_a_gap.loc[first_open_i + 1, "high"] *= 1.40
    res_gap = run_pairs_spread_kernel(
        {"A": df_a_gap, "B": df_b},
        params={"leg_a": "A", "leg_b": "B", "hedge_mode": "log_ratio", "z_window": 20, "z_entry": 1.2, "pair_stop_pct": 10.0},
    )
    assert res_gap["sim_trades"][0]["exit_reason"] == "pair_stop_gap"
    assert float(res_gap["sim_trades"][0]["mae_pct"]) >= 10.0

    # 9j. `--ablate-components` populates TrialLedger & correlated `N_eff_corr` cleanly on both new kernels
    mkt_dir = tmp_path / "mkt_ab"
    mkt_dir.mkdir()
    df_a.assign(funding_rate=0.0002).to_csv(mkt_dir / "AUSDT.csv.gz", index=False, compression="gzip")
    df_b.assign(funding_rate=0.0001).to_csv(mkt_dir / "BUSDT.csv.gz", index=False, compression="gzip")
    for name, spec_obj in (
        (
            "pairs",
            {
                "source_mode": "text_spec",
                "name": "pairs-ab",
                "archetype": "pairs_spread",
                "feasibility": {"tier": "LOW_RETAIL_VIABLE", "traffic_light": "GREEN", "barrier_codes": []},
                "kernel_params": {"pairs_spread": {"leg_a": "AUSDT", "leg_b": "BUSDT", "hedge_mode": "log_ratio", "z_window": 20, "z_entry": 1.2}},
                "faithful_spec": {"enabled_directions": ["LONG", "SHORT"], "z_stop": None, "pair_stop_pct": None},
                "hardened_spec": {"enabled_directions": ["LONG", "SHORT"], "z_stop": 4.0, "pair_stop_pct": 10.0},
            },
        ),
        (
            "carry",
            {
                "source_mode": "text_spec",
                "name": "carry-ab",
                "archetype": "funding_carry_arb",
                "feasibility": {"tier": "LOW_RETAIL_VIABLE", "traffic_light": "GREEN", "barrier_codes": []},
                "kernel_params": {"funding_carry": {"tradable_symbols": ["AUSDT"], "lookback_bars": 8, "entry_ann_funding_pct": 5.0}},
                "faithful_spec": {"enabled_directions": ["SHORT"]},
                "hardened_spec": {"enabled_directions": ["SHORT"]},
            },
        ),
    ):
        sp = tmp_path / f"{name}.json"
        sp.write_text(json.dumps(spec_obj), encoding="utf-8")
        out_r = run_replication(sp, mkt_dir, out_dir=tmp_path / f"rep_{name}", ablate_components=True, eval_tag="DEV")
        assert out_r["report"]["ablations"]
        assert int(out_r["report"]["dsr"]["n_raw"]) >= 3
        assert 1.0 <= float(out_r["report"]["dsr"]["n_eff_corr"]) <= float(out_r["report"]["dsr"]["n_raw"])


def test_v060_dual_spec_isolation_auto_timeframe_and_validator_hardening(tmp_path: Path) -> None:
    from rea_quant.reverse.replicate import _extract_kernel_params

    # 9k. Faithful vs Hardened dual-spec isolation on BOTH `asymmetric_cta` (`text_spec`) and `pairs_spread`
    cta_spec = {
        "source_mode": "text_spec",
        "archetype": "mean_reversion_oscillator",
        "kernel_params": {"asymmetric_cta": {"entry_primitive": "rsi_reversion", "init_sl_atr": None, "init_sl_pct": 20.0}},
        "faithful_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 99.0},
        "hardened_spec": {"enabled_directions": ["LONG"], "price_stop_pct": 20.0},
    }
    assert _extract_kernel_params(cta_spec, "asymmetric_cta", "faithful")["init_sl_pct"] == 99.0
    assert _extract_kernel_params(cta_spec, "asymmetric_cta", "hardened")["init_sl_pct"] == 20.0

    pairs_spec = {
        "source_mode": "text_spec",
        "archetype": "pairs_spread",
        "kernel_params": {"pairs_spread": {"leg_a": "A", "leg_b": "B", "z_stop": 4.0, "pair_stop_pct": 10.0}},
        "faithful_spec": {"enabled_directions": ["LONG", "SHORT"], "z_stop": None, "pair_stop_pct": None},
        "hardened_spec": {"enabled_directions": ["LONG", "SHORT"], "z_stop": 4.0, "pair_stop_pct": 10.0},
    }
    pf = _extract_kernel_params(pairs_spec, "pairs_spread", "faithful")
    ph = _extract_kernel_params(pairs_spec, "pairs_spread", "hardened")
    assert pf["z_stop"] is None and pf["pair_stop_pct"] is None
    assert ph["z_stop"] == 4.0 and ph["pair_stop_pct"] == 10.0

    # 9l. `exec_tf="auto"` auto-resolves `spec["timeframe"]` for `text_spec` & warns when source bars are coarser
    t0 = 1_735_689_600_000
    n_1h = 24 * 60
    x = np.arange(n_1h, dtype=float)
    closes_1h = 100.0 + 0.02 * x + 5.0 * np.sin(x * 0.04)
    df_1h = _make_ohlcv_df(t0, n_1h, bar_ms=3_600_000, closes=closes_1h)
    mkt_1h = tmp_path / "mkt_1h"
    mkt_1h.mkdir()
    df_1h.to_csv(mkt_1h / "BTCUSDT.csv.gz", index=False, compression="gzip")

    spec_1d = {
        "source_mode": "text_spec",
        "name": "auto-tf-1d",
        "archetype": "trend_momentum_breakout",
        "timeframe": "1d",
        "universe_symbols": ["BTCUSDT"],
        "feasibility": {"tier": "LOW_RETAIL_VIABLE", "traffic_light": "GREEN", "barrier_codes": []},
        "kernel_params": {"asymmetric_cta": {"entry_primitive": "bollinger_breakout", "bb_period": 10, "bb_std": 1.0}},
        "faithful_spec": {"enabled_directions": ["LONG"]},
        "hardened_spec": {"enabled_directions": ["LONG"]},
    }
    p_1d = tmp_path / "spec_1d.json"
    p_1d.write_text(json.dumps(spec_1d), encoding="utf-8")
    r_auto = run_replication(p_1d, mkt_1h, exec_tf="auto", out_dir=tmp_path / "r_auto")
    r_expl = run_replication(p_1d, mkt_1h, exec_tf="1d", out_dir=tmp_path / "r_expl")
    assert r_auto["report"]["headline"] == r_expl["report"]["headline"]

    # Finer requested TF (15m on 1h source) emits warning cleanly
    r_fine = run_replication(p_1d, mkt_1h, exec_tf="15m", out_dir=tmp_path / "r_fine")
    assert "EXEC_TF_FINER_THAN_SOURCE_BARS" in r_fine["report"]["warnings"]

    # 9m. Validator & Governance hardening against bypass attacks
    red_dir = tmp_path / "red_hardened"
    write_text_spec_package(
        red_dir,
        {
            "source_mode": "text_spec",
            "name": "red-opt",
            "archetype": "options_volatility_surface",
            "source_meta": {"title": "Opt", "source_type": "video"},
            "feasibility": {
                "tier": "HIGH_INSTITUTIONAL_BARRIER",
                "traffic_light": "RED",
                "barrier_codes": ["OPTIONS_SURFACE_DATA_BARRIER"],
            },
            "rule_provenance": {"explicit_rules": ["x"], "inferred_params~": {}, "unresolved_gaps": ["y"]},
        },
    )
    # Stripping feasibility from strategy_spec.json MUST fail both `check` AND `replicate`!
    sj = json.loads((red_dir / "strategy_spec.json").read_text(encoding="utf-8"))
    sj.pop("feasibility")
    (red_dir / "strategy_spec.json").write_text(json.dumps(sj), encoding="utf-8")
    v_strip = validate_strategy_package(red_dir)
    assert v_strip["ok"] is False
    with pytest.raises(ReplicationGovernanceError, match="missing `feasibility`"):
        run_replication(red_dir, mkt_1h, out_dir=tmp_path / "r_strip")

    # Mismatched (GREEN, HIGH_INSTITUTIONAL_BARRIER) rejected by write_text_spec_package
    with pytest.raises(ValueError, match="Inconsistent feasibility"):
        write_text_spec_package(
            tmp_path / "bad_mismatch",
            {
                "source_mode": "text_spec",
                "name": "bad",
                "feasibility": {"traffic_light": "GREEN", "tier": "HIGH_INSTITUTIONAL_BARRIER"},
            },
        )

    # Non-dict YAML frontmatter returns ok=False instead of crashing with AttributeError
    bad_yaml_dir = tmp_path / "bad_yaml"
    bad_yaml_dir.mkdir()
    (bad_yaml_dir / "STRATEGY.md").write_text("---\n- item1\n- item2\n---\nbody\n", encoding="utf-8")
    v_bad_yaml = validate_strategy_package(bad_yaml_dir)
    assert v_bad_yaml["ok"] is False

    # Hand-authored Chinese YELLOW text_spec passes `check`, while path traversal in strategymd-map fails Invariant 7
    zh_dir = tmp_path / "zh_yellow"
    zh_dir.mkdir()
    zh_spec = {
        "source_mode": "text_spec",
        "name": "zh-yellow-demo",
        "archetype": "trend_momentum_breakout",
        "feasibility": {
            "tier": "MEDIUM_NEEDS_TICK_DATA",
            "traffic_light": "YELLOW",
            "barrier_codes": ["COARSE_BAR_RESOLUTION_MISMATCH"],
            "requires_user_confirmation": True,
        },
        "kernel_params": {"asymmetric_cta": {"entry_primitive": "rsi_momentum"}},
        "faithful_spec": {"enabled_directions": ["LONG"]},
        "hardened_spec": {"enabled_directions": ["LONG"]},
    }
    (zh_dir / "strategy_spec.json").write_text(json.dumps(zh_spec, indent=2), encoding="utf-8")
    zh_md = (
        "---\n"
        "strategymd: 1\n"
        "source_mode: text_spec\n"
        "name: zh-yellow-demo\n"
        "source:\n  title: 中文测试\n  source_type: text\n"
        "feasibility:\n  tier: MEDIUM_NEEDS_TICK_DATA\n  traffic_light: YELLOW\n  barrier_codes: [COARSE_BAR_RESOLUTION_MISMATCH]\n"
        "inferred:\n  primary_archetype: trend_momentum_breakout\n"
        "disclaimer: 仅用于研究，不构成投资建议。\n"
        "---\n\n"
        "## 原文明确规则\n- 1m 突破\n\n"
        "## 推断参数 (`~`)\n- `init_sl_pct~`: 5%\n\n"
        "## 原文宣称表现\n- 未宣称\n\n"
        "```strategymd-map\n"
        "strategy_spec.json | 120 | spec\n"
        "```\n"
    )
    (zh_dir / "STRATEGY.md").write_text(zh_md, encoding="utf-8")
    assert validate_strategy_package(zh_dir)["ok"] is True

    # Inject path traversal into strategymd-map -> MUST fail Invariant 7
    (zh_dir / "STRATEGY.md").write_text(zh_md.replace("strategy_spec.json | 120", "../secret.txt | 120"), encoding="utf-8")
    v_trav = validate_strategy_package(zh_dir)
    assert v_trav["ok"] is False and any("Invariant 7" in e for e in v_trav["errors"])

    # CLI clean error handling: invalid JSON on render-spec & review on text_spec exit 2 cleanly (no traceback)
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert cli_main(["render-spec", str(bad_json), "-o", str(tmp_path / "broken_out")]) == 2
    assert cli_main(["review", str(zh_dir)]) == 2
    assert cli_main(["apply-review", str(zh_dir)]) == 2


def test_v060_xs_new_factors_and_ema_cross_exit_causality_canaries() -> None:
    from rea_quant.ingest.market_data import build_causal_universe_panel

    t0 = 1_735_689_600_000
    n = 90
    x = np.arange(n, dtype=float)
    mkt = {
        "BTCUSDT": _make_ohlcv_df(t0, n, closes=100.0 * np.exp(0.002 * x), funding_rate=0.0001),
        "ETHUSDT": _make_ohlcv_df(t0, n, closes=100.0 * np.exp(0.004 * x + 0.05 * np.sin(x * 0.2)), funding_rate=0.0004),
        "SOLUSDT": _make_ohlcv_df(t0, n, closes=100.0 * np.exp(-0.001 * x), funding_rate=-0.0003),
    }
    panel = build_causal_universe_panel(mkt, min_history_bars=10, shift_bars=1)
    t_chk = 50
    ts_chk = int(panel.close.index[t_chk])
    mkt_mut = {k: v.copy() for k, v in mkt.items()}
    mkt_mut["SOLUSDT"].loc[t_chk:, "close"] *= 4.0
    mkt_mut["SOLUSDT"].loc[t_chk:, "funding_rate"] = 0.05
    panel_mut = build_causal_universe_panel(mkt_mut, min_history_bars=10, shift_bars=1)
    for fac in ("ret_20d", "funding_carry_7d"):
        sc, _ = compute_causal_xs_factor_panel(panel, factor_name=fac)
        sc_m, _ = compute_causal_xs_factor_panel(panel_mut, factor_name=fac)
        pd.testing.assert_frame_equal(sc.loc[:ts_chk], sc_m.loc[:ts_chk])

    # `ema_cross_exit` mutation canary
    df_e = _make_ohlcv_df(t0, 140, closes=100.0 + 15.0 * np.sin(np.arange(140) * 0.12))
    ex_l, ex_s = compute_cta_exit_signals(df_e, exit_primitive="ema_cross_exit", exit_fast_span=5, exit_slow_span=15)
    assert ex_l.any() and ex_s.any()
    t_ex = int(np.flatnonzero(ex_l)[0])
    df_efut = df_e.copy()
    df_efut.loc[t_ex:, ["open", "high", "low", "close"]] *= 3.0
    ex_l_fut, _ = compute_cta_exit_signals(df_efut, exit_primitive="ema_cross_exit", exit_fast_span=5, exit_slow_span=15)
    assert np.array_equal(ex_l[: t_ex + 1], ex_l_fut[: t_ex + 1])
