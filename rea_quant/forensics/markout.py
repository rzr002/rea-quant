"""Multi-horizon pre-fill impulse, post-fill markout (full + still-open), and strictly causal copy-decay curve."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import format_bar_resolution, infer_bar_interval_sec, lookup_market_df
from rea_quant.schema import LedgerBundle

HORIZONS_SEC = (5, 10, 15, 30, 60, 120, 300, 900, 3600)
COPY_LAG_GRID_SEC = (0, 60, 300, 900, 3600)


def _lookup_price_at(
    df: pd.DataFrame,
    target_ms: int,
    col: str = "close",
    mode: str = "prev_completed",
    bar_ms: int | None = None,
) -> float | None:
    """Strictly causal price lookup with adaptive bar-interval staleness guard.

    Modes:
    - `next_open`: first bar with `ts_ms >= target_ms` (strictly causal delayed execution — NO lookahead!)
    - `prev_completed`: last bar whose close (`ts_ms + bar_ms`) is `<= target_ms`
    - `at_or_after_close`: first bar whose close (`ts_ms + bar_ms`) is `>= target_ms`
    """
    if df is None or df.empty or col not in df.columns:
        return None
    ts = df["ts_ms"].to_numpy(dtype=np.int64)
    b_ms = int(bar_ms) if bar_ms is not None else int(round(infer_bar_interval_sec(df) * 1000.0))
    max_stale_ms = max(900_000, int(b_ms * 2.5))

    if mode == "next_open":
        idx = int(np.searchsorted(ts, target_ms, side="left"))
        if idx < 0 or idx >= len(ts):
            return None
        if int(ts[idx]) - target_ms > max_stale_ms:
            return None
    elif mode == "at_or_after_close":
        close_ts = ts + b_ms
        idx = int(np.searchsorted(close_ts, target_ms, side="left"))
        if idx < 0 or idx >= len(ts):
            return None
        if int(close_ts[idx]) - target_ms > max_stale_ms:
            return None
    else:
        # prev_completed: strictly completed bar ending <= target_ms (or ts <= target_ms for 1s bars)
        if b_ms <= 2_000:
            idx = int(np.searchsorted(ts, target_ms, side="right")) - 1
            if idx < 0 or idx >= len(ts):
                return None
            if target_ms - int(ts[idx]) > max(30_000, b_ms * 5):
                return None
        else:
            close_ts = ts + b_ms
            idx = int(np.searchsorted(close_ts, target_ms, side="right")) - 1
            if idx < 0 or idx >= len(ts):
                return None
            if target_ms - int(close_ts[idx]) > max_stale_ms:
                return None

    val = float(df[col].iloc[idx])
    if not np.isfinite(val):
        return None
    # Allow 0.0 for binary prediction probability curves, require > 0 for standard assets
    is_prob = df.attrs.get("series_type") == "probability_curve"
    if is_prob:
        return val if val >= 0.0 else None
    return val if val > 0.0 else None


def _estimate_prediction_fee_rate(bundle: LedgerBundle) -> float:
    """Estimate empirical prediction-market taker fee coefficient `r` in `fee = r * p * (1 - p) * qty`."""
    ratios: list[float] = []
    for f in bundle.fills:
        if f.asset_class == "prediction" and f.event_type == "TRADE" and f.fee_quote > 1e-6 and 0.02 < f.price < 0.98 and f.qty > 0:
            denom = f.price * (1.0 - f.price) * f.qty
            if denom > 1e-9:
                ratios.append(f.fee_quote / denom)
    if len(ratios) >= 10:
        return float(np.clip(np.median(ratios), 0.001, 0.15))
    return 0.02


def compute_markout_and_copy_decay(bundle: LedgerBundle) -> dict[str, Any]:
    """Compute pre-fill impulse, multi-horizon post-fill markout, and matched-denominator copy-decay."""
    horizon_all: dict[int, list[float]] = {h: [] for h in HORIZONS_SEC}
    horizon_all_pp: dict[int, list[float]] = {h: [] for h in HORIZONS_SEC}
    horizon_open: dict[int, list[float]] = {h: [] for h in HORIZONS_SEC}
    horizon_src: dict[int, str] = {}
    pre_30s_moves: list[float] = []
    pre_5m_moves: list[float] = []
    is_pred_book = bool(bundle.positions) and all(p.asset_class == "prediction" for p in bundle.positions)

    for p in bundle.positions:
        ref_entry = p.initial_entry_price if (p.initial_entry_price and p.initial_entry_price > 0) else p.avg_entry_price
        if ref_entry <= 0:
            continue
        df_mkt = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
        df_1s = bundle.market_1s.get(p.native_position_id or "")
        if df_1s is None:
            df_1s = lookup_market_df(bundle.market_1s, p.canonical_symbol, p.raw_symbol)
        if df_mkt is None and df_1s is None:
            continue

        # Pre-fill impulse (strictly completed bars < open_ts_ms)
        if df_1s is not None:
            p_prev = _lookup_price_at(df_1s, p.open_ts_ms - 30_000, col="close", mode="prev_completed", bar_ms=1_000)
            p_now = _lookup_price_at(df_1s, p.open_ts_ms - 1_000, col="close", mode="prev_completed", bar_ms=1_000)
            if p_prev and p_now and p_prev > 0:
                pre_30s_moves.append(-p.signed_dir * (p_now / p_prev - 1.0) * 100.0)

        if df_mkt is not None:
            bar_sec = infer_bar_interval_sec(df_mkt)
            bar_ms = int(round(bar_sec * 1000.0))
            res_lbl = format_bar_resolution(bar_sec)
            # Pre-fill return over max(5m, 2*bar_sec) strictly before open_ts_ms
            pre_span_ms = max(300_000, 2 * bar_ms)
            p_prev5 = _lookup_price_at(df_mkt, p.open_ts_ms - pre_span_ms, col="close", mode="prev_completed", bar_ms=bar_ms)
            p_now1 = _lookup_price_at(df_mkt, p.open_ts_ms, col="close", mode="prev_completed", bar_ms=bar_ms)
            if p_prev5 and p_now1 and p_prev5 > 0:
                pre_5m_moves.append(p.signed_dir * (p_now1 / p_prev5 - 1.0) * 100.0)
        else:
            bar_sec = 60.0
            bar_ms = 60_000
            res_lbl = "1m"

        # Post-fill markouts — NEVER evaluate horizons finer than bar_sec unless df_1s is present!
        for h in HORIZONS_SEC:
            if h <= 120 and df_1s is not None:
                src_df = df_1s
                src_bar_ms = 1_000
                src_label = "1s"
            elif df_mkt is not None and h >= bar_sec:
                src_df = df_mkt
                src_bar_ms = bar_ms
                src_label = res_lbl
            else:
                continue

            horizon_src[h] = src_label
            px_h = _lookup_price_at(src_df, p.open_ts_ms + h * 1000, col="close", mode="at_or_after_close", bar_ms=src_bar_ms)
            if px_h is None:
                continue
            mk = p.signed_dir * (px_h / ref_entry - 1.0) * 100.0
            horizon_all[h].append(mk)
            if p.asset_class == "prediction":
                horizon_all_pp[h].append(p.signed_dir * (px_h - ref_entry) * 100.0)
            if p.close_ts_ms is None or p.close_ts_ms >= p.open_ts_ms + h * 1000:
                horizon_open[h].append(mk)

    markout_rows: list[dict[str, Any]] = []
    for h in HORIZONS_SEC:
        vals = horizon_all[h]
        if not vals:
            continue
        ovals = horizon_open[h]
        row: dict[str, Any] = {
            "horizon_sec": h,
            "source": horizon_src.get(h, "1m"),
            "all_n": len(vals),
            "all_median_pct": round(float(np.median(vals)), 4),
            "all_iqr_pct": [round(float(np.percentile(vals, 25)), 4), round(float(np.percentile(vals, 75)), 4)],
            "all_positive_rate": round(sum(1 for x in vals if x > 0) / len(vals), 4),
            "still_open_n": len(ovals),
            "still_open_median_pct": round(float(np.median(ovals)), 4) if ovals else None,
        }
        if horizon_all_pp[h]:
            row["all_median_pp"] = round(float(np.median(horizon_all_pp[h])), 4)
        markout_rows.append(row)

    # Strictly causal, matched-denominator Copy-Decay latency curve (+0s, +1m, +5m, +15m, +1h)
    closed_positions = [
        p
        for p in bundle.positions
        if p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED")
        or (p.status not in ("OPEN", "TRANSFERRED_OUT", "PARTIALLY_CLOSED") and p.close_ts_ms is not None)
    ]
    total_closed_pnl = sum(p.net_pnl_quote for p in closed_positions)
    pred_fee_rate = _estimate_prediction_fee_rate(bundle) if is_pred_book else 0.0

    copy_decay: list[dict[str, Any]] = []
    for lag_s in COPY_LAG_GRID_SEC:
        if lag_s == 0:
            copy_decay.append(
                {
                    "lag_sec": 0,
                    "net_pnl_usd": round(total_closed_pnl, 2),
                    "matched_base_pnl_usd": round(total_closed_pnl, 2),
                    "retention": 1.0,
                    "evaluated_n": len(closed_positions),
                    "coverage": 1.0 if closed_positions else 0.0,
                }
            )
            continue

        lag_pnl = 0.0
        matched_base_pnl = 0.0
        eval_n = 0
        for p in closed_positions:
            if p.close_ts_ms is None or p.avg_entry_price <= 0:
                continue
            df_mkt = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
            if df_mkt is None or df_mkt.empty:
                continue
            bar_sec = infer_bar_interval_sec(df_mkt)
            # Gate sub-bar copy-decay lags unless finer 1s bars exist
            if lag_s < bar_sec:
                df_1s = lookup_market_df(bundle.market_1s, p.canonical_symbol, p.raw_symbol)
                if df_1s is None:
                    continue
                use_df = df_1s
                use_bar_ms = 1_000
            else:
                use_df = df_mkt
                use_bar_ms = int(round(bar_sec * 1000.0))

            if p.asset_class == "prediction":
                # Strictly causal delayed open: first bar whose open timestamp >= open_ts + lag!
                ep_lag = _lookup_price_at(use_df, p.open_ts_ms + lag_s * 1000, col="open", mode="next_open", bar_ms=use_bar_ms)
                if ep_lag is None:
                    continue
                # Binary contracts settle at avg_exit_price (0.0 or 1.0) on resolution
                xp_lag = p.avg_exit_price if p.avg_exit_price is not None else _lookup_price_at(
                    use_df, p.close_ts_ms + lag_s * 1000, col="open", mode="next_open", bar_ms=use_bar_ms
                )
                if xp_lag is None:
                    continue
                qty_eff = max(p.total_entry_qty, p.total_exit_qty)
                ep_eff = min(0.995, ep_lag + 0.005)  # 0.5c retail ask spread
                fee_est = pred_fee_rate * ep_eff * (1.0 - ep_eff) * qty_eff
                pnl_i = p.signed_dir * (xp_lag - ep_eff) * qty_eff - fee_est
            else:
                slip = 0.0005
                replayed_fills = False
                pnl_i = 0.0

                # Prefer exact fill-by-fill delayed replay on balanced reconciled positions
                # (prevents lump-sum turnover artifacts on pyramided / partially-scaled positions!)
                e_fills = p.entry_fills
                x_fills = p.exit_fills
                e_qty = sum(f.qty for f in e_fills)
                x_qty = sum(f.qty for f in x_fills)
                if (
                    e_fills
                    and x_fills
                    and e_qty > 1e-12
                    and x_qty > 1e-12
                    and abs(e_qty - x_qty) / max(e_qty, x_qty) <= 0.05
                ):
                    entry_val = 0.0
                    exit_val = 0.0
                    all_ok = True
                    for f in e_fills:
                        px_e = _lookup_price_at(
                            use_df, f.timestamp_ms + lag_s * 1000, col="open", mode="next_open", bar_ms=use_bar_ms
                        )
                        if px_e is None or px_e <= 0:
                            all_ok = False
                            break
                        entry_val += f.qty * px_e * (1.0 + p.signed_dir * slip)
                    if all_ok:
                        for f in x_fills:
                            px_x = _lookup_price_at(
                                use_df, f.timestamp_ms + lag_s * 1000, col="open", mode="next_open", bar_ms=use_bar_ms
                            )
                            if px_x is None or px_x <= 0:
                                all_ok = False
                                break
                            exit_val += f.qty * px_x * (1.0 - p.signed_dir * slip)
                    if all_ok and entry_val > 0 and exit_val > 0:
                        e_vwap_eff = entry_val / e_qty
                        x_vwap_eff = exit_val / x_qty
                        matched_q = min(e_qty, x_qty)
                        pnl_i = p.signed_dir * (x_vwap_eff - e_vwap_eff) * matched_q + p.total_funding_quote
                        replayed_fills = True

                if not replayed_fills:
                    ep_lag = _lookup_price_at(
                        use_df, p.open_ts_ms + lag_s * 1000, col="open", mode="next_open", bar_ms=use_bar_ms
                    )
                    xp_lag = _lookup_price_at(
                        use_df, p.close_ts_ms + lag_s * 1000, col="open", mode="next_open", bar_ms=use_bar_ms
                    )
                    if ep_lag is None or xp_lag is None or ep_lag <= 0:
                        continue
                    ep_eff = ep_lag * (1.0 + p.signed_dir * slip)
                    xp_eff = xp_lag * (1.0 - p.signed_dir * slip)
                    ret = p.signed_dir * (xp_eff / ep_eff - 1.0)
                    eff_notional = (
                        p.peak_notional_usd if p.peak_notional_usd > 0 else (p.total_exit_qty * p.avg_entry_price)
                    )
                    pnl_i = ret * eff_notional + p.total_funding_quote

            lag_pnl += pnl_i
            matched_base_pnl += p.net_pnl_quote
            eval_n += 1

        if eval_n > 0:
            # Matched-subset denominator: numerator and denominator cover the EXACT same `eval_n` positions!
            ret_ratio = (lag_pnl / matched_base_pnl) if abs(matched_base_pnl) > 1e-6 else 0.0
            copy_decay.append(
                {
                    "lag_sec": lag_s,
                    "net_pnl_usd": round(lag_pnl, 2),
                    "matched_base_pnl_usd": round(matched_base_pnl, 2),
                    "retention": round(ret_ratio, 4),
                    "evaluated_n": eval_n,
                    "coverage": round(eval_n / max(1, len(closed_positions)), 4),
                }
            )

    half_life_sec: float | None = None
    for row in copy_decay:
        if row["lag_sec"] > 0 and row["evaluated_n"] >= 5 and row["retention"] <= 0.50:
            half_life_sec = float(row["lag_sec"])
            break

    return {
        "pre_fill_30s_adverse_impulse_median_pct": round(float(np.median(pre_30s_moves)), 4) if pre_30s_moves else None,
        "pre_fill_5m_aligned_return_median_pct": round(float(np.median(pre_5m_moves)), 4) if pre_5m_moves else None,
        "markout_table": markout_rows,
        "copy_decay": copy_decay,
        "alpha_half_life_sec": half_life_sec,
    }
