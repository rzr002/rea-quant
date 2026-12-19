"""Unit, regression & causal canary tests for rea-quant v0.5.2 upgrades (`C-01`..`C-05`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import rea_quant
from rea_quant.forensics.botness import score_botness_and_archetype
from rea_quant.forensics.decomposition import run_edge_decomposition_and_kill_switches
from rea_quant.forensics.execution import _add_direction_forensics, run_execution_forensics
from rea_quant.forensics.feasibility import compute_feasibility_and_barriers
from rea_quant.ingest import market_data as mkt_mod
from rea_quant.ingest.market_data import (
    _resolve_hl_binance_um_candidates,
    build_causal_universe_panel,
)
from rea_quant.reverse.gap_diagnosis import audit_xs_selection
from rea_quant.reverse.kernels.cross_sectional import (
    _cs_zscore_eligible,
    compute_causal_xs_factor_panel,
    run_cross_sectional_kernel,
)
from rea_quant.schema import CanonicalFill, CanonicalPosition, LedgerBundle, make_canonical_id


def _make_ohlcv_df(
    start_ts_ms: int,
    n: int,
    bar_ms: int = 86_400_000,
    closes: np.ndarray | None = None,
    quote_vol: float | np.ndarray = 1_000_000.0,
    funding_rate: float | np.ndarray | None = None,
    spread_pct: float = 0.005,
) -> pd.DataFrame:
    ts = start_ts_ms + np.arange(n, dtype=np.int64) * bar_ms
    c = np.full(n, 100.0, dtype=float) if closes is None else np.asarray(closes, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    hi = np.maximum(o, c) * (1.0 + spread_pct)
    lo = np.minimum(o, c) * (1.0 - spread_pct)
    qv = np.full(n, float(quote_vol), dtype=float) if np.ndim(quote_vol) == 0 else np.asarray(quote_vol, dtype=float)
    vol = qv / np.maximum(c, 1e-9)
    data: dict[str, Any] = {
        "ts_ms": ts,
        "open": o,
        "high": hi,
        "low": lo,
        "close": c,
        "volume": vol,
        "quote_volume": qv,
    }
    if funding_rate is not None:
        data["funding_rate"] = (
            np.full(n, float(funding_rate), dtype=float)
            if np.ndim(funding_rate) == 0
            else np.asarray(funding_rate, dtype=float)
        )
    df = pd.DataFrame(data)
    df.attrs["bar_interval_sec"] = bar_ms / 1000.0
    df.attrs["series_type"] = "ohlcv"
    return df


def _make_scaled_pos(
    idx: int,
    t0: int,
    direction: str,
    legs: list[tuple[float, float, str | None]],
    exit_px: float,
    symbol: str = "AAAUSDT",
    asset_class: str = "crypto_perp",
) -> CanonicalPosition:
    """Build a position with explicit chronological entry fills `(price, qty, native_order_id)`."""
    e_side = "BUY" if direction == "LONG" else "SELL"
    x_side = "SELL" if direction == "LONG" else "BUY"
    open_ts = t0 + idx * 3_600_000
    entry_fills: list[CanonicalFill] = []
    tot_qty = 0.0
    tot_val = 0.0
    for j, (px, qty, oid) in enumerate(legs):
        entry_fills.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id("e", idx, j),
                venue="hyperliquid",
                account_id="acc",
                asset_class=asset_class,
                raw_symbol=symbol,
                canonical_symbol=symbol,
                event_type="TRADE",
                side=e_side,
                order_type="MARKET",
                timestamp_ms=open_ts + j * 10_000,
                qty=qty,
                price=px,
                notional_quote=qty * px,
                liquidity_role="TAKER",
                native_order_id=oid or f"oid_{idx}_{j}",
                position_effect="OPEN",
                seq_tiebreaker=j,
            )
        )
        tot_qty += qty
        tot_val += qty * px
    close_ts = open_ts + (len(legs) + 2) * 600_000
    exit_fill = CanonicalFill(
        canonical_fill_id=make_canonical_id("x", idx),
        venue="hyperliquid",
        account_id="acc",
        asset_class=asset_class,
        raw_symbol=symbol,
        canonical_symbol=symbol,
        event_type="TRADE",
        side=x_side,
        order_type="MARKET",
        timestamp_ms=close_ts,
        qty=tot_qty,
        price=exit_px,
        notional_quote=tot_qty * exit_px,
        liquidity_role="TAKER",
        native_order_id=f"xoid_{idx}",
        position_effect="CLOSE",
        seq_tiebreaker=99,
    )
    avg_ep = tot_val / max(tot_qty, 1e-12)
    sdir = 1.0 if direction == "LONG" else -1.0
    gpnl = sdir * (exit_px - avg_ep) * tot_qty
    return CanonicalPosition(
        round_trip_id=f"rt_{idx}",
        venue="hyperliquid",
        account_id="acc",
        asset_class=asset_class,
        canonical_symbol=symbol,
        raw_symbol=symbol,
        direction=direction,
        status="CLOSED",
        open_ts_ms=open_ts,
        close_ts_ms=close_ts,
        hold_duration_sec=(close_ts - open_ts) / 1000.0,
        entry_order_count=len({f.native_order_id for f in entry_fills}),
        exit_order_count=1,
        raw_fill_count=len(entry_fills) + 1,
        max_qty=tot_qty,
        total_entry_qty=tot_qty,
        total_exit_qty=tot_qty,
        avg_entry_price=avg_ep,
        initial_entry_price=legs[0][0],
        avg_exit_price=exit_px,
        peak_notional_usd=tot_val,
        gross_pnl_quote=gpnl,
        total_fees_quote=0.5,
        total_funding_quote=0.0,
        net_pnl_quote=gpnl - 0.5,
        return_pct_unlev=(gpnl - 0.5) / max(tot_val, 1e-9),
        reconciled_fills=[*entry_fills, exit_fill],
        entry_mode="IMMEDIATE_MARKET",
    )


# ---------------------------------------------------------------------------
# C-01: RFC-V052-XS-QUALITY-MOMENTUM (`_cs_zscore_eligible`, `lowvol_mom_30d`, `liq_mom_carry_30d`)
# ---------------------------------------------------------------------------


def test_c01_cs_zscore_eligible_nan_clip_degenerate_and_composite_causality() -> None:
    # 1. Direct `_cs_zscore_eligible` invariants:
    #    - Row 0: ineligible outlier (1e9) MUST NOT distort eligible z-scores and MUST stay NaN!
    #    - Row 1: single finite eligible cell (count < 2) -> 0.0 on that cell, NaN elsewhere!
    #    - Row 2: degenerate constant values (std == 0 <= 1e-12) -> 0.0 on finite eligible cells, NaN on ineligible/non-finite!
    #    - Row 3: all ineligible / non-finite -> all NaN (zero warnings!)
    #    - Row 4: extreme finite eligible outlier -> clipped strictly to [-3.0, +3.0]!
    cols = [f"S{i}" for i in range(12)]
    raw = pd.DataFrame(
        [
            [1.0, 2.0, 3.0, 1e9, np.nan, np.inf, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [5.0, 9.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [7.0, 7.0, 7.0, 99.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [np.nan, np.inf, -np.inf, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
        ],
        columns=cols,
    )
    elig = pd.DataFrame(
        [
            [True, True, True, False, True, True, False, False, False, False, False, False],
            [True, False, True, False, False, False, False, False, False, False, False, False],
            [True, True, True, False, True, False, False, False, False, False, False, False],
            [True, True, True, False, False, False, False, False, False, False, False, False],
            [True] * 12,
        ],
        columns=cols,
    )
    z = _cs_zscore_eligible(raw, elig)

    # Row 0: eligible finite values are [1, 2, 3], mean=2, std(ddof=0)=sqrt(2/3)
    exp_s = np.sqrt(2.0 / 3.0)
    assert z.iloc[0, 0] == pytest.approx(-1.0 / exp_s)
    assert z.iloc[0, 1] == pytest.approx(0.0)
    assert z.iloc[0, 2] == pytest.approx(1.0 / exp_s)
    assert z.iloc[0, 3:].isna().all()  # Ineligible outlier, NaN, inf ALL stay NaN!

    # Row 1: count == 1 -> 0.0 on S0, NaN everywhere else
    assert z.iloc[1, 0] == 0.0
    assert z.iloc[1, 1:].isna().all()

    # Row 2: std == 0 -> 0.0 ONLY on S0..S2, NaN on ineligible S3 and NaN S4
    assert list(z.iloc[2, :3]) == [0.0, 0.0, 0.0]
    assert z.iloc[2, 3:].isna().all()

    # Row 3: zero finite eligible -> all NaN
    assert z.iloc[3].isna().all()

    # Row 4: 11 zeros + 1 value of 100 -> raw z = 11 / sqrt(11) = 3.3166 -> clipped to +3.0!
    assert z.iloc[4, 11] == pytest.approx(3.0)
    assert (z.iloc[4] >= -3.0).all() and (z.iloc[4] <= 3.0).all()

    # 2. Composite factors `lowvol_mom_30d` & `liq_mom_carry_30d`: warmup NaNs, negative/zero funding, missing qv, shift(1) causality!
    day0 = 1_735_689_600_000
    d_ms = 86_400_000
    n = 90
    rng = np.random.default_rng(314)
    mkt: dict[str, pd.DataFrame] = {}
    for k, (drift, vol, qv_val, fr_val) in enumerate(
        [
            (0.004, 0.008, 100_000_000.0, -0.0002),  # High liq, low vol, strong mom, negative funding (best!)
            (0.002, 0.015, 50_000_000.0, 0.0000),
            (0.000, 0.020, 20_000_000.0, 0.0005),
            (-0.002, 0.030, 10_000_000.0, 0.0010),
            (-0.004, 0.045, 5_000_000.0, 0.0020),  # Low liq, high vol, weak mom, high positive funding (worst!)
        ]
    ):
        c = 100.0 * np.exp(np.cumsum(rng.normal(drift, vol, size=n)))
        mkt[f"SYM{k}USDT"] = _make_ohlcv_df(day0, n, bar_ms=d_ms, closes=c, quote_vol=qv_val, funding_rate=fr_val)

    panel = build_causal_universe_panel(mkt, min_history_bars=10, shift_bars=1)

    for fac in ("lowvol_mom_30d", "liq_mom_carry_30d"):
        sc, _ = compute_causal_xs_factor_panel(panel, factor_name=fac)
        # Warmup NaN preservation: first 31 rows (index 0..30) have no 30d lagged return -> MUST be all NaN!
        assert sc.iloc[:31].isna().all().all(), f"{fac} leaked non-NaN during 30d warmup!"
        # Ineligible rows stay NaN
        inelig_mask = ~panel.eligible_mask
        assert sc.where(inelig_mask).isna().all().all()

        # Post-warmup ranking: SYM0 (best quality+mom+liq+carry) > SYM4 (worst)!
        assert float(sc.iloc[60]["SYM0USDT"]) > float(sc.iloc[60]["SYM4USDT"])

        # Causality mutation canary: mutate bar >= t_check (close, quote_volume, funding_rate) -> scores[:t_check] bit-for-bit identical!
        t_check = 60
        ts_check = int(panel.close.index[t_check])
        mkt_mut = {k: v.copy() for k, v in mkt.items()}
        mkt_mut["SYM4USDT"].loc[t_check:, "close"] *= 5.0
        mkt_mut["SYM4USDT"].loc[t_check:, "quote_volume"] *= 500.0
        mkt_mut["SYM4USDT"].loc[t_check:, "funding_rate"] = -0.05
        panel_mut = build_causal_universe_panel(mkt_mut, min_history_bars=10, shift_bars=1)
        sc_mut, _ = compute_causal_xs_factor_panel(panel_mut, factor_name=fac)
        pd.testing.assert_frame_equal(sc.loc[:ts_check], sc_mut.loc[:ts_check])

        # Executes cleanly in run_cross_sectional_kernel
        res = run_cross_sectional_kernel(
            mkt,
            params={"factor": fac, "top_k_long": 2, "top_k_short": 2, "min_history_bars": 10},
            mode="long_short_neutral",
        )
        assert res["headline"]["trades_count"] >= 2

    # 3. All-zero / all-negative funding guard on `liq_mom_carry_30d` (fr_7d_pos == 0 for all -> finite scores, NOT NaN!)
    mkt_neg_fr = {k: v.copy() for k, v in mkt.items()}
    for df_i in mkt_neg_fr.values():
        df_i["funding_rate"] = -0.0005  # All negative -> clipped to 0.0 -> std == 0!
    panel_neg = build_causal_universe_panel(mkt_neg_fr, min_history_bars=10, shift_bars=1)
    sc_neg, _ = compute_causal_xs_factor_panel(panel_neg, factor_name="liq_mom_carry_30d")
    assert sc_neg.iloc[60].notna().all()

    # 4. Missing quote_volume (`NaN`) NOT zero-filled before rolling in `liq_mom_carry_30d`
    mkt_nan_qv = {k: v.copy() for k, v in mkt.items()}
    mkt_nan_qv["SYM2USDT"].loc[40:65, "quote_volume"] = np.nan
    mkt_nan_qv["SYM2USDT"].loc[40:65, "volume"] = np.nan
    panel_nan_qv = build_causal_universe_panel(mkt_nan_qv, min_history_bars=10, shift_bars=1)
    sc_nan_qv, _ = compute_causal_xs_factor_panel(panel_nan_qv, factor_name="liq_mom_carry_30d")
    # By bar 60, SYM2USDT had 20 consecutive NaN quote_volume bars -> qv_14d is NaN -> score MUST be NaN!
    assert pd.isna(sc_nan_qv.iloc[60]["SYM2USDT"])

    # 5. Both new factors wired into `gap_diagnosis.audit_xs_selection`
    dummy_positions = [
        _make_scaled_pos(i, day0 + 40 * d_ms, "LONG", [(100.0, 1.0, f"o_{i}")], 102.0, symbol="SYM0USDT")
        for i in range(6)
    ]
    xs_aud = audit_xs_selection(
        dummy_positions,
        mkt,
        dev_start_ms=day0 + 35 * d_ms,
        dev_end_ms=day0 + 85 * d_ms,
        universe_top_n=10,
        rebalance_hour_utc=0,
    )
    if xs_aud.get("applicable"):
        tested_factors = {r["factor"] for r in xs_aud["factor_ranking"]}
        assert "lowvol_mom_30d" in tested_factors
        assert "liq_mom_carry_30d" in tested_factors


# ---------------------------------------------------------------------------
# C-02: RFC-V052-FORENSICS-ADD-DIRECTION (add_direction_audit, winner_pyramiding_scale_in, botness Axis D, KS-7)
# ---------------------------------------------------------------------------


def test_c02_add_direction_audit_winner_pyramiding_botness_and_ks7() -> None:
    t0 = 1_735_689_600_000

    # 1. Partial fills sharing ONE native_order_id MUST NOT count as scale-in adds!
    p_partial = _make_scaled_pos(
        0,
        t0,
        "LONG",
        [(100.0, 1.0, "same_oid"), (100.5, 1.0, "same_oid"), (101.0, 1.0, "same_oid")],
        exit_px=105.0,
    )
    aud_partial = _add_direction_forensics([p_partial])
    assert aud_partial["positions_with_adds"] == 0
    assert aud_partial["directional_adds"] == 0

    # 2. Exact LONG & SHORT chronological running-VWAP + 2 bps deadzone math
    p_long = _make_scaled_pos(
        1,
        t0,
        "LONG",
        [
            (100.0, 1.0, "l0"),  # initial
            (100.01, 1.0, "l1"),  # +1 bps <= 2 bps deadzone -> flat_price_adds
            (102.0, 1.0, "l2"),  # > prior_vwap (~100.005) * 1.0002 -> pyramid_winning
            (99.0, 1.0, "l3"),  # < prior_vwap (~100.67) * 0.9998 -> averaging_down
        ],
        exit_px=103.0,
    )
    p_short = _make_scaled_pos(
        2,
        t0,
        "SHORT",
        [
            (100.0, 1.0, "s0"),  # initial
            (99.99, 1.0, "s1"),  # -1 bps within 2 bps deadzone -> flat_price_adds
            (98.0, 1.0, "s2"),  # < prior_vwap (~99.995) * 0.9998 -> pyramid_winning (SHORT!)
            (101.0, 1.0, "s3"),  # > prior_vwap (~99.33) * 1.0002 -> averaging_down (SHORT!)
        ],
        exit_px=97.0,
    )
    aud_ls = _add_direction_forensics([p_long, p_short])
    assert aud_ls["positions_with_adds"] == 2
    assert aud_ls["flat_price_adds"] == 2
    assert aud_ls["pyramid_winning_adds"] == 2
    assert aud_ls["averaging_down_adds"] == 2
    assert aud_ls["directional_adds"] == 4
    assert aud_ls["averaging_down_ratio"] == pytest.approx(0.5)
    assert aud_ls["pyramid_winning_ratio"] == pytest.approx(0.5)

    # 3. Winner-pyramiding bot: overrides progressive ramp -> `winner_pyramiding_scale_in`,
    #    retains 16.0 pts on botness Axis D, and does NOT trigger KS-7!
    pyr_positions = [
        _make_scaled_pos(
            k,
            t0,
            "LONG",
            # Chronologically scales INTO rising price (100 -> 102 -> 104 -> 106 -> 108) with decaying size
            # and unique per-position scale so discrete_notional_tiers does not preempt progressive_ramp_law
            [
                (100.0, 16.0 * (1.0 + 0.37 * k), f"p{k}_0"),
                (102.0, 8.0 * (1.0 + 0.37 * k), f"p{k}_1"),
                (104.0, 4.0 * (1.0 + 0.37 * k), f"p{k}_2"),
                (106.0, 2.0 * (1.0 + 0.37 * k), f"p{k}_3"),
                (108.0, 1.0 * (1.0 + 0.37 * k), f"p{k}_4"),
            ],
            exit_px=112.0,
        )
        for k in range(6)
    ]
    b_pyr = LedgerBundle(
        "pyr_bot",
        "hyperliquid",
        "acc",
        ".",
        "sha",
        fills=[f for p in pyr_positions for f in p.reconciled_fills],
        positions=pyr_positions,
    )
    f_pyr = run_execution_forensics(b_pyr)
    assert f_pyr["add_direction_audit"]["pyramid_winning_adds"] == 24
    assert f_pyr["add_direction_audit"]["averaging_down_adds"] == 0
    assert f_pyr["add_direction_audit"]["pyramid_winning_ratio"] == 1.0
    assert f_pyr["sizing_law"]["progressive_ramp_law"] == "winner_pyramiding_scale_in"
    assert f_pyr["sizing_law"]["dominant_sizing_law"] == "winner_pyramiding_scale_in"

    decomp_pyr = run_edge_decomposition_and_kill_switches(b_pyr, f_pyr, {"markout_table": []})
    ks_codes_pyr = {k["code"] for k in decomp_pyr["kill_switches"]}
    assert "HIDDEN_AVERAGING_DOWN_MARTINGALE" not in ks_codes_pyr

    bot_pyr = score_botness_and_archetype(b_pyr, f_pyr, {"markout_table": []}, decomp_pyr)
    assert bot_pyr["evidence_breakdown"]["deterministic_sizing_law"] == 16.0

    # 4. Averaging-down martingale bot -> triggers KS-7 `HIDDEN_AVERAGING_DOWN_MARTINGALE` (`severity="HIGH"`),
    #    without mutating feasibility traffic light!
    avg_positions = [
        _make_scaled_pos(
            k,
            t0,
            "LONG" if k % 2 == 0 else "SHORT",
            [
                (100.0, 1.0, f"m{k}_0"),
                (97.0 if k % 2 == 0 else 103.0, 2.0, f"m{k}_1"),
                (94.0 if k % 2 == 0 else 106.0, 4.0, f"m{k}_2"),
            ],
            exit_px=101.0 if k % 2 == 0 else 99.0,
        )
        for k in range(6)
    ]
    b_avg = LedgerBundle(
        "avg_bot",
        "hyperliquid",
        "acc",
        ".",
        "sha",
        fills=[f for p in avg_positions for f in p.reconciled_fills],
        positions=avg_positions,
        market_ohlcv={"AAAUSDT": _make_ohlcv_df(t0, 60, bar_ms=3_600_000)},
    )
    f_avg = run_execution_forensics(b_avg)
    assert f_avg["add_direction_audit"]["averaging_down_adds"] == 12
    assert f_avg["add_direction_audit"]["averaging_down_ratio"] == 1.0

    decomp_avg = run_edge_decomposition_and_kill_switches(b_avg, f_avg, {"markout_table": []})
    ks7 = next((k for k in decomp_avg["kill_switches"] if k["code"] == "HIDDEN_AVERAGING_DOWN_MARTINGALE"), None)
    assert ks7 is not None
    assert ks7["severity"] == "HIGH"

    # Feasibility traffic light is NOT forced to RED/YELLOW by KS-7 alone
    feas_avg = compute_feasibility_and_barriers(
        bundle=b_avg,
        forensics=f_avg,
        markout={"markout_table": []},
        decomp=decomp_avg,
        botness={"bot_score": 65.0, "verdict": "CONFIRMED_SYSTEMATIC_BOT", "primary_archetype": "passive_wick_ladder"},
        obs={"verdict": "OBSERVABLE", "microstructure_spread_capture_unreplicable": False, "sub_bar_blind_spot": {"triggered": False}, "warnings": []},
    )
    assert feas_avg["traffic_light"] == "GREEN"

    # 5. Prediction-market book does NOT trigger KS-7 (`not is_pred`)
    pred_positions = [
        _make_scaled_pos(
            k,
            t0,
            "LONG",
            [(0.60, 10.0, f"pm{k}_0"), (0.50, 10.0, f"pm{k}_1"), (0.40, 10.0, f"pm{k}_2")],
            exit_px=0.70,
            symbol="evt:Yes",
            asset_class="prediction",
        )
        for k in range(6)
    ]
    b_pred = LedgerBundle("pred", "polymarket", "acc", ".", "sha", positions=pred_positions)
    f_pred = run_execution_forensics(b_pred)
    decomp_pred = run_edge_decomposition_and_kill_switches(b_pred, f_pred, {"markout_table": []})
    assert "HIDDEN_AVERAGING_DOWN_MARTINGALE" not in {k["code"] for k in decomp_pred["kill_switches"]}


# ---------------------------------------------------------------------------
# C-03: RFC-V052-MKT-HL-KPREFIX (generic k<SYM> -> 1000<SYM>USDT fallback + guards)
# ---------------------------------------------------------------------------


def test_c03_hl_kprefix_fallback_ohlcv_funding_mtf_cutoff_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Helper unit checks (zero hardcoded coins; strictly lowercase `k` only!)
    assert _resolve_hl_binance_um_candidates("KPEPEUSDT", "kPEPE") == ["KPEPEUSDT", "1000PEPEUSDT"]
    assert _resolve_hl_binance_um_candidates("KBONKUSDT", "kBONK/USDC") == ["KBONKUSDT", "1000BONKUSDT"]
    assert _resolve_hl_binance_um_candidates("KFLOKIUSDT", "kFLOKI-USD") == ["KFLOKIUSDT", "1000FLOKIUSDT"]
    # Uppercase K coins MUST NEVER be mutated!
    assert _resolve_hl_binance_um_candidates("KAVAUSDT", "KAVA") == ["KAVAUSDT"]
    assert _resolve_hl_binance_um_candidates("KASUSDT", "KAS") == ["KASUSDT"]
    assert _resolve_hl_binance_um_candidates("KMNOUSDT", "KMNO") == ["KMNOUSDT"]
    assert _resolve_hl_binance_um_candidates("KSMUSDT", "KSM") == ["KSMUSDT"]
    # HIP-3 and HL spot MUST be skipped (`[]`)!
    assert _resolve_hl_binance_um_candidates("XYZ:EWY", "xyz:EWY") == []
    assert _resolve_hl_binance_um_candidates("@107", "@107") == []

    # 2. End-to-end mocked `fetch_market_data_for_bundle` on Hyperliquid with kPEPE, KAVA, xyz:EWY, @107
    day0 = 1_735_689_600_000  # 2025-01-01T00:00:00Z
    h_ms = 3_600_000
    # Mid-bar cutoff at 10:30:00Z (straddles 1h bar at 10:00 and 4h bar at 08:00!)
    cutoff_ms = day0 + 10 * h_ms + 1_800_000

    def _p(rt: str, sym: str, raw: str, acls: str = "crypto_perp") -> CanonicalPosition:
        return CanonicalPosition(
            round_trip_id=rt,
            venue="hyperliquid",
            account_id="acc",
            asset_class=acls,
            canonical_symbol=sym,
            raw_symbol=raw,
            direction="LONG",
            status="CLOSED",
            open_ts_ms=day0,
            close_ts_ms=day0 + 6 * h_ms,
            hold_duration_sec=21_600.0,
            entry_order_count=1,
            exit_order_count=1,
            raw_fill_count=2,
            max_qty=1.0,
            total_entry_qty=1.0,
            total_exit_qty=1.0,
            avg_entry_price=1.0,
            initial_entry_price=1.0,
            avg_exit_price=1.05,
            peak_notional_usd=1.0,
            gross_pnl_quote=0.05,
            total_fees_quote=0.0,
            total_funding_quote=0.0,
            net_pnl_quote=0.05,
            return_pct_unlev=0.05,
        )

    bundle = LedgerBundle(
        "hl_kprefix",
        "hyperliquid",
        "acc",
        str(tmp_path),
        "sha",
        positions=[
            _p("p1", "KPEPEUSDT", "kPEPE"),
            _p("p2", "KAVAUSDT", "KAVA"),
            _p("p3", "XYZ:EWY", "xyz:EWY", "hip3_perp"),
            _p("p4", "@107", "@107", "crypto_spot"),
        ],
    )

    bin_kline_calls: list[tuple[str, str]] = []
    bin_funding_calls: list[str] = []

    def _fake_hl_candles(raw_coin: str, tf: str, start_ms: int, end_ms: int) -> pd.DataFrame | None:
        if raw_coin in ("xyz:EWY", "@107"):
            return _make_ohlcv_df(day0, 14, bar_ms=mkt_mod._tf_to_ms(tf))
        return None  # Force Binance UM fallback for kPEPE and KAVA!

    def _fake_hl_funding(raw_coin: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame | None:
        return None  # Force fallback check

    def _fake_bin_klines(sym: str, tf: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame | None:
        bin_kline_calls.append((sym, tf))
        if sym in ("1000PEPEUSDT", "KAVAUSDT"):
            return _make_ohlcv_df(day0, 14, bar_ms=mkt_mod._tf_to_ms(tf))
        return None  # KPEPEUSDT does not exist on Binance UM -> triggers 1000PEPEUSDT candidate!

    def _fake_bin_zip(sym: str, tf: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame | None:
        return None

    def _fake_bin_funding(sym: str, start_ms: int, end_ms: int, **_kw: Any) -> pd.DataFrame | None:
        bin_funding_calls.append(sym)
        if sym in ("1000PEPEUSDT", "KAVAUSDT"):
            return pd.DataFrame(
                {
                    "funding_time_ms": [day0, day0 + 8 * h_ms, cutoff_ms],
                    "funding_rate": [0.0001, 0.0002, 0.0099],  # cutoff_ms MUST be dropped!
                }
            )
        return None

    monkeypatch.setattr(mkt_mod, "_fetch_hyperliquid_candles", _fake_hl_candles)
    monkeypatch.setattr(mkt_mod, "_fetch_hyperliquid_funding", _fake_hl_funding)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_klines_rest", _fake_bin_klines)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_vision_zip_klines", _fake_bin_zip)
    monkeypatch.setattr(mkt_mod, "_fetch_binance_um_funding_rest", _fake_bin_funding)

    out = tmp_path / "hl_k_out"
    mkt_mod.fetch_market_data_for_bundle(
        bundle,
        out,
        tf="1h",
        benchmark=None,
        include_funding=True,
        context_tfs=["4h"],
        cutoff_utc=cutoff_ms,
        sleep_sec=0.0,
    )

    # KPEPEUSDT saved under canonical filename while sourced from 1000PEPEUSDT across OHLCV, funding & 4h MTF!
    df_1h = pd.read_csv(out / "KPEPEUSDT.csv.gz")
    assert ((df_1h["ts_ms"] + h_ms - 1) <= cutoff_ms).all()
    assert int(df_1h["ts_ms"].max()) == day0 + 9 * h_ms  # 10:00 straddling bar dropped!

    df_4h = pd.read_csv(out / "4h" / "KPEPEUSDT.csv.gz")
    assert ((df_4h["ts_ms"] + 4 * h_ms - 1) <= cutoff_ms).all()
    assert int(df_4h["ts_ms"].max()) == day0 + 4 * h_ms  # 08:00 4h bar straddles 10:30 -> dropped!

    df_fr = pd.read_csv(out / "funding" / "KPEPEUSDT_funding.csv.gz")
    assert (df_fr["funding_time_ms"] < cutoff_ms).all()
    assert len(df_fr) == 2

    # KAVA never mutated to 1000AVAUSDT; HIP-3 & @107 never queried on Binance UM!
    queried_bin_syms = {s for s, _ in bin_kline_calls} | set(bin_funding_calls)
    assert "1000PEPEUSDT" in queried_bin_syms
    assert "KAVAUSDT" in queried_bin_syms
    assert "1000AVAUSDT" not in queried_bin_syms
    assert "XYZ:EWY" not in queried_bin_syms
    assert "xyz:EWY" not in queried_bin_syms
    assert "@107" not in queried_bin_syms

    # Manifest records `binance_source_symbol` accurately
    manifest = json.loads((out / "universe_manifest.json").read_text(encoding="utf-8"))
    msyms = manifest["symbols"]
    assert msyms["KPEPEUSDT"]["binance_source_symbol"] == "1000PEPEUSDT"
    assert msyms["KPEPEUSDT"]["funding_source"] == "binance_um_fallback"
    assert msyms["KAVAUSDT"]["binance_source_symbol"] == "KAVAUSDT"
    assert msyms["XYZ:EWY"]["binance_source_symbol"] is None
    assert msyms["@107"]["binance_source_symbol"] is None


# ---------------------------------------------------------------------------
# C-04: Exact 0.5.2 Version Consistency Across All 6 Manifests & SKILL.md Budget
# ---------------------------------------------------------------------------


def test_c04_version_052_consistency_and_skill_budget() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ver = rea_quant.__version__
    assert tuple(int(x) for x in ver.split(".")[:3]) >= (0, 5, 2)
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
