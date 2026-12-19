"""Strictly Causal Dual-Coin Pairs Spread & Single-Venue Spot-Perp Funding Carry Kernels (`v0.6.0`)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.ingest.market_data import infer_bar_interval_sec
from rea_quant.reverse.kernels import (
    _validate_float_param,
    _validate_int_param,
    build_daily_mtm_dataframe,
    compute_causal_bar_qv_24h_lag,
    resolve_causal_bar_universe,
    summarize_kernel_result,
    utc_day_str,
)


def _align_bar_funding(
    ordered: pd.DataFrame,
    sym: str,
    funding_map: dict[str, pd.DataFrame] | None,
    bar_ms: int,
) -> np.ndarray:
    ts_arr = ordered["ts_ms"].to_numpy(dtype=np.int64)
    fmap = funding_map or {}
    if sym in fmap and fmap[sym] is not None and not fmap[sym].empty:
        fdf = fmap[sym].copy()
        fdf["_bts"] = (fdf["funding_time_ms"].astype("int64") // bar_ms) * bar_ms
        f_ser = fdf.groupby("_bts")["funding_rate"].sum()
        return pd.Series(ts_arr).map(f_ser).fillna(0.0).to_numpy(dtype=float)
    if "funding_rate" in ordered.columns:
        return pd.to_numeric(ordered["funding_rate"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return np.zeros(len(ordered), dtype=float)


def compute_causal_pairs_spread_series(
    close_a: pd.Series,
    close_b: pd.Series,
    hedge_mode: str = "rolling_ols",
    beta_window: int = 120,
    z_window: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly lagged (`<= t-1` ONLY) `(z_lag, beta_lag)` arrays for a 2-symbol spread.

    Zero-lookahead invariant:
    - For `rolling_ols`: `beta_raw[k]` uses `log(A), log(B)` over `[k-beta_window+1 .. k]`, shifted by 1
      (`beta_lag[k]` uses `<= k-1`), then `spread[k] = log(A[k]) - beta_lag[k] * log(B[k])`, then
      rolling z-score over `z_window` is shifted by 1 (`z_lag[t]` uses strictly `<= t-1`).
    - For `log_ratio` / `ratio`: `spread` uses `log(A/B)` or `A/B`, rolling z-score shifted by 1.
    """
    hmode = str(hedge_mode or "rolling_ols").strip().lower()
    if hmode not in ("rolling_ols", "log_ratio", "ratio"):
        raise ValueError(f"Unsupported pairs hedge_mode: {hedge_mode!r} (allowed: rolling_ols, log_ratio, ratio)")
    bw = _validate_int_param(beta_window, "beta_window", 10)
    zw = _validate_int_param(z_window, "z_window", 5)

    pa_raw = pd.to_numeric(close_a, errors="coerce").astype(float)
    pb_raw = pd.to_numeric(close_b, errors="coerce").astype(float)
    pa = pa_raw.where(np.isfinite(pa_raw) & (pa_raw > 0.0))
    pb = pb_raw.where(np.isfinite(pb_raw) & (pb_raw > 0.0))

    if hmode == "rolling_ols":
        la = np.log(pa)
        lb = np.log(pb)
        cov_ab = la.rolling(bw, min_periods=bw).cov(lb)
        var_b_raw = lb.rolling(bw, min_periods=bw).var()
        var_b = var_b_raw.where(var_b_raw > 1e-12)
        beta_raw = (cov_ab / var_b).clip(lower=0.25, upper=4.0)
        beta_lag_for_spread = beta_raw.shift(1)
        spread = la - beta_lag_for_spread * lb
        # Beta reported for bar t execution at open[t] uses completed bars <= t-1
        beta_exec_lag = beta_raw.shift(1).to_numpy(dtype=float)
    elif hmode == "log_ratio":
        spread = np.log(pa / pb)
        beta_exec_lag = np.ones(len(pa), dtype=float)
    else:  # ratio
        spread = pa / pb
        beta_exec_lag = np.ones(len(pa), dtype=float)

    mu = spread.rolling(zw, min_periods=zw).mean()
    sd_raw = spread.rolling(zw, min_periods=zw).std(ddof=0)
    sd = sd_raw.where(sd_raw > 1e-12)
    z_lag = ((spread - mu) / sd).shift(1).to_numpy(dtype=float)
    return z_lag, beta_exec_lag


def run_pairs_spread_kernel(
    market_ohlcv: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
    funding_map: dict[str, pd.DataFrame] | None = None,
    initial_equity: float = 10_000.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    since_ms: int | None = None,
    until_ms: int | None = None,
    benchmark_daily_rets: pd.Series | None = None,
    rf_annual_pct: float = 4.0,
    warmup_end_ts_ms: int | None = None,
) -> dict[str, Any]:
    """Run strictly causal 2-symbol pairs spread mean-reversion or ratio-rotation kernel."""
    cfg = dict(params or {})
    pair_cfg = cfg.get("pair") or cfg.get("tradable_symbols") or cfg.get("universe_symbols")
    leg_a = cfg.get("leg_a") or (pair_cfg[0] if isinstance(pair_cfg, (list, tuple)) and len(pair_cfg) >= 2 else None)
    leg_b = cfg.get("leg_b") or (pair_cfg[1] if isinstance(pair_cfg, (list, tuple)) and len(pair_cfg) >= 2 else None)
    if not leg_a or not leg_b:
        avail = sorted(k for k, v in market_ohlcv.items() if v is not None and not v.empty)
        if len(avail) < 2:
            raise ValueError("pairs_spread requires at least 2 symbols (`leg_a`, `leg_b` or `pair: [A, B]`)")
        leg_a, leg_b = avail[0], avail[1]
    leg_a = str(leg_a).strip().upper()
    leg_b = str(leg_b).strip().upper()
    if leg_a == leg_b:
        raise ValueError(f"pairs_spread requires two distinct symbols, got {leg_a!r} and {leg_b!r}")

    sym_lookup = {k.upper(): k for k in market_ohlcv}
    if leg_a not in sym_lookup or leg_b not in sym_lookup:
        raise ValueError(f"pairs_spread symbols ({leg_a}, {leg_b}) not found in market_ohlcv")
    key_a, key_b = sym_lookup[leg_a], sym_lookup[leg_b]

    pair_mode = str(cfg.get("pair_mode", "market_neutral")).strip().lower()
    if pair_mode not in ("market_neutral", "ratio_rotation"):
        raise ValueError(f"Unsupported pair_mode: {pair_mode!r} (allowed: market_neutral, ratio_rotation)")
    hedge_mode = str(cfg.get("hedge_mode", "rolling_ols" if pair_mode == "market_neutral" else "ratio")).strip().lower()
    beta_window = _validate_int_param(cfg.get("beta_window", 120), "beta_window", 10)
    z_window = _validate_int_param(cfg.get("z_window", 21), "z_window", 5)
    z_entry = _validate_float_param(cfg.get("z_entry", 2.0), "z_entry", 1e-6)
    z_entry_long = _validate_float_param(cfg.get("z_entry_long", z_entry), "z_entry_long", 1e-6)
    z_entry_short = _validate_float_param(cfg.get("z_entry_short", z_entry), "z_entry_short", 1e-6)
    z_exit = _validate_float_param(cfg.get("z_exit", 0.0), "z_exit", -10.0, 10.0)
    raw_z_stop = cfg.get("z_stop", 4.0) if "z_stop" in cfg else 4.0
    z_stop: float | None = _validate_float_param(raw_z_stop, "z_stop", 1e-6) if raw_z_stop is not None else None
    raw_pair_stop = cfg.get("pair_stop_pct", 10.0) if "pair_stop_pct" in cfg else 10.0
    pair_stop_pct: float | None = (
        _validate_float_param(raw_pair_stop, "pair_stop_pct", 1e-6) if raw_pair_stop is not None else None
    )
    raw_mhb = cfg.get("max_hold_bars")
    max_hold_bars: int | None = _validate_int_param(raw_mhb, "max_hold_bars", 1) if raw_mhb is not None else None
    gross_leverage = _validate_float_param(cfg.get("gross_leverage", 1.0), "gross_leverage", 0.05, 10.0)
    cooldown_bars = _validate_int_param(cfg.get("cooldown_bars", 1), "cooldown_bars", 0)
    directions = [str(d).upper() for d in (cfg.get("directions") or ["LONG", "SHORT"])]
    allow_long = "LONG" in directions
    allow_short = "SHORT" in directions

    taker_rate = float(taker_fee_bps) / 10_000.0
    slip_rate = float(slippage_bps) / 10_000.0

    df_a = market_ohlcv[key_a].sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    df_b = market_ohlcv[key_b].sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    if until_ms is not None:
        df_a = df_a[df_a["ts_ms"] < until_ms].reset_index(drop=True)
        df_b = df_b[df_b["ts_ms"] < until_ms].reset_index(drop=True)

    bar_sec = infer_bar_interval_sec(df_a)
    bar_ms = max(1_000, int(round(bar_sec * 1000.0)))
    df_a = df_a.assign(_fr_a=_align_bar_funding(df_a, key_a, funding_map, bar_ms))
    df_b = df_b.assign(_fr_b=_align_bar_funding(df_b, key_b, funding_map, bar_ms))

    merged = pd.merge(
        df_a[["ts_ms", "open", "high", "low", "close", "_fr_a"]],
        df_b[["ts_ms", "open", "high", "low", "close", "_fr_b"]],
        on="ts_ms",
        suffixes=("_a", "_b"),
        how="inner",
    ).sort_values("ts_ms").reset_index(drop=True)

    max_leg_bars = max(len(df_a), len(df_b))
    extra_warnings: list[str] = []
    if max_leg_bars > 0 and len(merged) < int(0.90 * max_leg_bars):
        extra_warnings.append("PAIRS_ASYMMETRIC_TIMESTAMP_COVERAGE")

    if len(merged) < max(z_window + 3, 10):
        empty_daily = build_daily_mtm_dataframe([], {}, initial_equity, benchmark_daily_rets=benchmark_daily_rets, warmup_end_ts_ms=warmup_end_ts_ms)
        summary = summarize_kernel_result(
            [], empty_daily, initial_equity, [initial_equity], [initial_equity], 0.0, 0, 0, extra_warnings=extra_warnings, rf_annual_pct=rf_annual_pct
        )
        return {"sim_trades": [], "daily_mtm_df": empty_daily, **summary}

    z_lag, beta_lag = compute_causal_pairs_spread_series(
        merged["close_a"],
        merged["close_b"],
        hedge_mode=hedge_mode,
        beta_window=beta_window,
        z_window=z_window,
    )

    ts_arr = merged["ts_ms"].to_numpy(dtype=np.int64)
    oa = merged["open_a"].to_numpy(dtype=float)
    ha = merged["high_a"].to_numpy(dtype=float)
    la = merged["low_a"].to_numpy(dtype=float)
    ca = merged["close_a"].to_numpy(dtype=float)
    fra = merged["_fr_a"].to_numpy(dtype=float)
    ob = merged["open_b"].to_numpy(dtype=float)
    hb = merged["high_b"].to_numpy(dtype=float)
    lb = merged["low_b"].to_numpy(dtype=float)
    cb = merged["close_b"].to_numpy(dtype=float)
    frb = merged["_fr_b"].to_numpy(dtype=float)

    eval_indices = [
        i
        for i in range(len(merged))
        if (since_ms is None or int(ts_arr[i]) >= since_ms) and (until_ms is None or int(ts_arr[i]) < until_ms)
    ]
    if not eval_indices:
        empty_daily = build_daily_mtm_dataframe([], {}, initial_equity, benchmark_daily_rets=benchmark_daily_rets, warmup_end_ts_ms=warmup_end_ts_ms)
        summary = summarize_kernel_result([], empty_daily, initial_equity, [initial_equity], [initial_equity], 0.0, 0, 0, rf_annual_pct=rf_annual_pct)
        return {"sim_trades": [], "daily_mtm_df": empty_daily, **summary}

    realized_equity = float(initial_equity)
    realized_eq_trace: list[float] = [realized_equity]
    worst_intraday_eq_trace: list[float] = [realized_equity]
    realized_daily_pnl: dict[str, float] = defaultdict(float)
    bar_mtm_rows: list[dict[str, Any]] = []
    sim_trades: list[dict[str, Any]] = []
    trade_counter = 0
    total_turnover = 0.0
    cooldown = 0
    pos: dict[str, Any] | None = None
    pair_label = f"{leg_a}/{leg_b}"

    def _close_pair(
        cur_pos: dict[str, Any],
        exit_ts: int,
        raw_xa: float,
        raw_xb: float,
        reason: str,
        charge_exit: bool = True,
        pnl_cap_usd: float | None = None,
    ) -> None:
        nonlocal realized_equity, trade_counter, total_turnover, cooldown
        da, db = int(cur_pos["dir_a"]), int(cur_pos["dir_b"])
        qa, qb = float(cur_pos["qty_a"]), float(cur_pos["qty_b"])
        ea, eb = float(cur_pos["entry_a"]), float(cur_pos["entry_b"])
        xa = raw_xa * (1.0 - da * slip_rate) if (charge_exit and qa > 0) else raw_xa
        xb = raw_xb * (1.0 - db * slip_rate) if (charge_exit and qb > 0) else raw_xb
        gross_pnl = (da * qa * (xa - ea)) + (db * qb * (xb - eb))
        exit_ntl = (qa * xa) + (qb * xb)
        if pnl_cap_usd is not None:
            # Conservative stop fill: stop trigger loss PLUS exit slippage on both legs
            cap_with_slip = pnl_cap_usd - (exit_ntl * slip_rate if charge_exit else 0.0)
            if gross_pnl < cap_with_slip:
                gross_pnl = cap_with_slip
        exit_fee = exit_ntl * taker_rate if charge_exit else 0.0
        tot_fee = float(cur_pos["entry_fee"]) + exit_fee
        funding_acc = float(cur_pos["funding_acc"])
        net_pnl = gross_pnl - tot_fee + funding_acc

        realized_equity += gross_pnl - exit_fee
        if charge_exit:
            total_turnover += exit_ntl
        realized_daily_pnl[utc_day_str(exit_ts)] += net_pnl
        realized_eq_trace.append(realized_equity)
        trade_counter += 1
        sim_trades.append(
            {
                "trade_id": f"pair_{trade_counter:05d}",
                "symbol": pair_label if pair_mode == "market_neutral" else (leg_a if qa > 0 else leg_b),
                "direction": "LONG" if int(cur_pos["spread_dir"]) == 1 else "SHORT",
                "arm_ts_ms": int(cur_pos["open_ts_ms"]),
                "open_ts_ms": int(cur_pos["open_ts_ms"]),
                "close_ts_ms": int(exit_ts),
                "entry_px": round(float(ea / max(eb, 1e-12)), 8) if pair_mode == "market_neutral" else round(float(ea if qa > 0 else eb), 8),
                "exit_px": round(float(xa / max(xb, 1e-12)), 8) if pair_mode == "market_neutral" else round(float(xa if qa > 0 else xb), 8),
                "qty": round(float(qa + qb), 8),
                "notional_usd": round(float(cur_pos["open_notional"]), 4),
                "rungs_filled": 1,
                "adds_count": 0,
                "mae_pct": round(float(cur_pos["mae_pct"]), 4),
                "gross_pnl_usd": round(float(gross_pnl), 6),
                "fee_usd": round(float(tot_fee), 6),
                "funding_usd": round(float(funding_acc), 6),
                "net_pnl_usd": round(float(net_pnl), 6),
                "exit_reason": reason,
            }
        )
        cooldown = cooldown_bars

    last_valid_a = float("nan")
    last_valid_b = float("nan")

    for i in eval_indices:
        ts_ms = int(ts_arr[i])
        bar_start_eq = realized_equity
        bar_entry_fee = 0.0
        bar_worst_float = 0.0
        zi = float(z_lag[i])
        bi = float(beta_lag[i]) if np.isfinite(beta_lag[i]) and beta_lag[i] > 0 else 1.0

        oa_i, ha_i, la_i, ca_i = float(oa[i]), float(ha[i]), float(la[i]), float(ca[i])
        ob_i, hb_i, lb_i, cb_i = float(ob[i]), float(hb[i]), float(lb[i]), float(cb[i])
        bar_prices_ok = all(
            np.isfinite(v) and v > 0.0 for v in (oa_i, ha_i, la_i, ca_i, ob_i, hb_i, lb_i, cb_i)
        )
        if np.isfinite(ca_i) and ca_i > 0.0:
            last_valid_a = ca_i
        elif np.isfinite(oa_i) and oa_i > 0.0:
            last_valid_a = oa_i
        if np.isfinite(cb_i) and cb_i > 0.0:
            last_valid_b = cb_i
        elif np.isfinite(ob_i) and ob_i > 0.0:
            last_valid_b = ob_i

        if cooldown > 0:
            cooldown -= 1

        # 1. Manage existing paired position
        if pos is not None:
            pos["bars_held"] += 1
            sdir = int(pos["spread_dir"])
            da, db = int(pos["dir_a"]), int(pos["dir_b"])
            qa, qb = float(pos["qty_a"]), float(pos["qty_b"])
            ea, eb = float(pos["entry_a"]), float(pos["entry_b"])
            open_eq = float(pos["open_equity"])

            eff_oa = oa_i if (np.isfinite(oa_i) and oa_i > 0.0) else (last_valid_a if np.isfinite(last_valid_a) else ea)
            eff_ob = ob_i if (np.isfinite(ob_i) and ob_i > 0.0) else (last_valid_b if np.isfinite(last_valid_b) else eb)
            eff_ha = ha_i if (np.isfinite(ha_i) and ha_i > 0.0) else eff_oa
            eff_la = la_i if (np.isfinite(la_i) and la_i > 0.0) else eff_oa
            eff_hb = hb_i if (np.isfinite(hb_i) and hb_i > 0.0) else eff_ob
            eff_lb = lb_i if (np.isfinite(lb_i) and lb_i > 0.0) else eff_ob
            eff_ca = ca_i if (np.isfinite(ca_i) and ca_i > 0.0) else eff_oa
            eff_cb = cb_i if (np.isfinite(cb_i) and cb_i > 0.0) else eff_ob

            # Priority 1: Adverse open-gap pair stop
            open_pnl = (da * qa * (eff_oa - ea)) + (db * qb * (eff_ob - eb))
            if pair_stop_pct is not None and open_eq > 0 and (-open_pnl / open_eq) * 100.0 >= pair_stop_pct:
                pos["mae_pct"] = max(float(pos["mae_pct"]), (-open_pnl / open_eq) * 100.0)
                bar_worst_float += open_pnl
                _close_pair(pos, ts_ms, eff_oa, eff_ob, "pair_stop_gap", charge_exit=True)
                pos = None
            else:
                # Priority 2: Causal z-score signal exit / z-stop / max-hold exit at open[i]
                exit_reason = None
                if bar_prices_ok:
                    if pair_mode == "market_neutral" and np.isfinite(zi):
                        if (sdir == 1 and zi >= z_exit) or (sdir == -1 and zi <= -z_exit):
                            exit_reason = "z_mean_reversion_exit"
                        elif z_stop is not None and ((sdir == 1 and zi <= -z_stop) or (sdir == -1 and zi >= z_stop)):
                            exit_reason = "z_divergence_stop"
                    elif pair_mode == "ratio_rotation" and np.isfinite(zi):
                        if (sdir == 1 and zi >= z_entry_short) or (sdir == -1 and zi <= -z_entry_long):
                            exit_reason = "ratio_rotation_switch"
                    if exit_reason is None and max_hold_bars is not None and pos["bars_held"] >= max_hold_bars:
                        exit_reason = "time_exit"

                if exit_reason is not None:
                    bar_worst_float += open_pnl
                    _close_pair(pos, ts_ms, eff_oa, eff_ob, exit_reason, charge_exit=True)
                    pos = None
                    if exit_reason == "ratio_rotation_switch":
                        cooldown = 0  # Allow immediate rotation switch at open[i]
                else:
                    # Priority 3: Intrabar worst-case combined pair stop-first check
                    adv_a = eff_la if da == 1 else eff_ha
                    adv_b = eff_lb if db == 1 else eff_hb
                    worst_pnl = (da * qa * (adv_a - ea)) + (db * qb * (adv_b - eb))
                    mae_now = max(0.0, (-worst_pnl / max(open_eq, 1e-12)) * 100.0)
                    pos["mae_pct"] = max(float(pos["mae_pct"]), mae_now)
                    if pair_stop_pct is not None and open_eq > 0 and mae_now >= pair_stop_pct:
                        stop_loss_usd = -(pair_stop_pct / 100.0) * open_eq
                        bar_worst_float += stop_loss_usd
                        _close_pair(pos, ts_ms, adv_a, adv_b, "pair_stop_loss", charge_exit=True, pnl_cap_usd=stop_loss_usd)
                        pos = None
                    else:
                        bar_worst_float += worst_pnl
                        # Funding settlement at close[i]
                        f_cf = (-da * fra[i] * qa * eff_ca) + (-db * frb[i] * qb * eff_cb)
                        if f_cf != 0.0 and np.isfinite(f_cf):
                            pos["funding_acc"] += f_cf
                            realized_equity += f_cf

        # 2. Evaluate new pair entry strictly at open[i] from z_lag[i] (<= i-1)
        if pos is None and cooldown == 0 and bar_prices_ok and np.isfinite(zi) and realized_equity > 1.0:
            want_long_spread = allow_long and (zi <= -z_entry_long)
            want_short_spread = allow_short and (zi >= z_entry_short)
            if want_long_spread or want_short_spread:
                sdir = 1 if want_long_spread else -1
                open_eq = max(realized_equity, 1.0)
                if pair_mode == "market_neutral":
                    da, db = sdir, -sdir
                    ea = oa_i * (1.0 + da * slip_rate)
                    eb = ob_i * (1.0 + db * slip_rate)
                    beta_eff = float(np.clip(bi, 0.25, 4.0)) if hedge_mode == "rolling_ols" else 1.0
                    w_a = 1.0 / (1.0 + beta_eff)
                    w_b = beta_eff / (1.0 + beta_eff)
                    qa = (open_eq * gross_leverage * w_a) / max(ea, 1e-12)
                    qb = (open_eq * gross_leverage * w_b) / max(eb, 1e-12)
                else:
                    # ratio_rotation: LONG_SPREAD holds leg_a long; SHORT_SPREAD holds leg_b long
                    if sdir == 1:
                        da, db = 1, 0
                        ea = oa_i * (1.0 + slip_rate)
                        eb = ob_i
                        qa = (open_eq * gross_leverage) / max(ea, 1e-12)
                        qb = 0.0
                    else:
                        da, db = 0, 1
                        ea = oa_i
                        eb = ob_i * (1.0 + slip_rate)
                        qa = 0.0
                        qb = (open_eq * gross_leverage) / max(eb, 1e-12)

                open_ntl = (qa * ea) + (qb * eb)
                entry_fee = open_ntl * taker_rate
                realized_equity -= entry_fee
                bar_entry_fee += entry_fee
                total_turnover += open_ntl

                adv_a = la_i if da == 1 else ha_i
                adv_b = lb_i if db == 1 else hb_i
                worst_entry_pnl = (da * qa * (adv_a - ea)) + (db * qb * (adv_b - eb))
                mae_entry = max(0.0, (-worst_entry_pnl / open_eq) * 100.0)

                cand_pos = {
                    "spread_dir": sdir,
                    "dir_a": da,
                    "dir_b": db,
                    "qty_a": qa,
                    "qty_b": qb,
                    "entry_a": ea,
                    "entry_b": eb,
                    "open_notional": open_ntl,
                    "open_equity": open_eq,
                    "open_ts_ms": ts_ms,
                    "entry_fee": entry_fee,
                    "funding_acc": 0.0,
                    "bars_held": 0,
                    "mae_pct": mae_entry,
                }
                # Immediate entry-bar stop-first check
                if pair_stop_pct is not None and mae_entry >= pair_stop_pct:
                    stop_loss_usd = -(pair_stop_pct / 100.0) * open_eq
                    bar_worst_float += stop_loss_usd
                    _close_pair(cand_pos, ts_ms, adv_a, adv_b, "pair_stop_entrybar", charge_exit=True, pnl_cap_usd=stop_loss_usd)
                else:
                    bar_worst_float += worst_entry_pnl
                    f_cf = (-da * fra[i] * qa * ca_i) + (-db * frb[i] * qb * cb_i)
                    if f_cf != 0.0 and np.isfinite(f_cf):
                        cand_pos["funding_acc"] += f_cf
                        realized_equity += f_cf
                    pos = cand_pos

        # 3. Bar-level EOD MTM
        close_float = 0.0
        gross_exp = 0.0
        if pos is not None:
            mtm_ca = ca_i if (np.isfinite(ca_i) and ca_i > 0.0) else (last_valid_a if np.isfinite(last_valid_a) else float(pos["entry_a"]))
            mtm_cb = cb_i if (np.isfinite(cb_i) and cb_i > 0.0) else (last_valid_b if np.isfinite(last_valid_b) else float(pos["entry_b"]))
            close_float = (int(pos["dir_a"]) * float(pos["qty_a"]) * (mtm_ca - float(pos["entry_a"]))) + (
                int(pos["dir_b"]) * float(pos["qty_b"]) * (mtm_cb - float(pos["entry_b"]))
            )
            gross_exp = (float(pos["qty_a"]) * mtm_ca) + (float(pos["qty_b"]) * mtm_cb)
        mtm_eq = realized_equity + close_float
        worst_eq = min(mtm_eq, bar_start_eq - bar_entry_fee + bar_worst_float, realized_equity)
        worst_intraday_eq_trace.append(worst_eq)
        bar_mtm_rows.append(
            {
                "ts_ms": ts_ms,
                "mtm_equity": mtm_eq,
                "active_positions_count": 1 if pos is not None else 0,
                "gross_exposure_pct": (gross_exp / max(mtm_eq, 1.0)) * 100.0,
                "cash_regime_on": pos is None,
            }
        )

    final_i = eval_indices[-1]
    if pos is not None:
        fin_a = float(ca[final_i]) if (np.isfinite(ca[final_i]) and ca[final_i] > 0.0) else (last_valid_a if np.isfinite(last_valid_a) else float(pos["entry_a"]))
        fin_b = float(cb[final_i]) if (np.isfinite(cb[final_i]) and cb[final_i] > 0.0) else (last_valid_b if np.isfinite(last_valid_b) else float(pos["entry_b"]))
        _close_pair(pos, int(ts_arr[final_i]), fin_a, fin_b, "end_of_window", charge_exit=False)
        pos = None

    daily_df = build_daily_mtm_dataframe(
        bar_mtm_rows,
        realized_daily_pnl,
        initial_equity,
        benchmark_daily_rets=benchmark_daily_rets,
        warmup_end_ts_ms=warmup_end_ts_ms,
    )
    summary = summarize_kernel_result(
        sim_trades=sim_trades,
        daily_df=daily_df,
        initial_equity=initial_equity,
        realized_equity_trace=realized_eq_trace,
        worst_intraday_equity_trace=worst_intraday_eq_trace,
        total_turnover_usd=total_turnover,
        start_ts_ms=int(ts_arr[eval_indices[0]]),
        end_ts_ms=int(ts_arr[eval_indices[-1]]),
        benchmark_daily_rets=benchmark_daily_rets,
        extra_warnings=extra_warnings,
        rf_annual_pct=rf_annual_pct,
    )
    return {
        "sim_trades": sim_trades,
        "daily_mtm_df": daily_df,
        **summary,
    }


def compute_causal_funding_carry_signal(
    funding_bar: np.ndarray | pd.Series,
    bar_sec: float,
    lookback_bars: int = 24,
) -> np.ndarray:
    """Compute strictly lagged (`<= t-1` ONLY) annualized trailing funding rate in percent (`%`).

    Requires a full `lookback_bars` completed warmup window (`min_periods=lb`) so partial warmup
    windows never bias/understate annualized funding.
    """
    lb = _validate_int_param(lookback_bars, "lookback_bars", 1)
    fr_s = pd.Series(np.asarray(funding_bar, dtype=float))
    trailing_sum_lag = fr_s.rolling(lb, min_periods=lb).sum().shift(1)
    window_sec = max(float(lb) * max(float(bar_sec), 1.0), 1.0)
    ann_factor = (365.0 * 86_400.0) / window_sec
    return (trailing_sum_lag * ann_factor * 100.0).to_numpy(dtype=float)


def run_funding_carry_kernel(
    market_ohlcv: dict[str, pd.DataFrame],
    params: dict[str, Any] | None = None,
    funding_map: dict[str, pd.DataFrame] | None = None,
    initial_equity: float = 10_000.0,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    slippage_bps: float = 5.0,
    since_ms: int | None = None,
    until_ms: int | None = None,
    universe_top_n: int | None = None,
    min_listing_age_days: float | None = None,
    benchmark_daily_rets: pd.Series | None = None,
    rf_annual_pct: float = 4.0,
    warmup_end_ts_ms: int | None = None,
) -> dict[str, Any]:
    """Run strictly causal single-venue Spot-Perp delta-neutral funding carry kernel (`v0.6.0`).

    Accounting invariants:
    - Signal at bar `t` uses strictly lagged trailing funding `<= t-1`; enters/exits at `open[t]`.
    - Charges realistic entry & exit transaction costs + slippage on BOTH legs (Spot + Perp).
    - Short Perp + Long Spot cancels directional beta; when `spot_close` or `mark_close` is present,
      entry/exit spot reference strictly uses `spot_open`/`mark_open` or causal lagged `spot_close[t-1]`/
      `mark_close[t-1]` (zero lookahead and exact entry/MTM/exit basis reconciliation); otherwise uses
      perp prices for both legs and emits `SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED`.
    - Settles exact funding cashflow `+fr[t] * qty * close[t]` on every bar `t` while open.
    """
    cfg = dict(params or {})
    lookback_bars = _validate_int_param(cfg.get("lookback_bars", 24), "lookback_bars", 1)
    entry_ann_funding_pct = _validate_float_param(cfg.get("entry_ann_funding_pct", 5.0), "entry_ann_funding_pct")
    exit_ann_funding_pct = _validate_float_param(cfg.get("exit_ann_funding_pct", 0.0), "exit_ann_funding_pct")
    min_hold_bars = _validate_int_param(cfg.get("min_hold_bars", 24), "min_hold_bars", 1)
    perp_notional_pct_equity = _validate_float_param(
        cfg.get("perp_notional_pct_equity", 0.50), "perp_notional_pct_equity", 0.05, 2.0
    )
    max_positions = _validate_int_param(cfg.get("max_positions", cfg.get("max_concurrent_positions", 5)), "max_positions", 1)
    spot_fee_bps = _validate_float_param(
        cfg.get("spot_fee_bps", taker_fee_bps), "spot_fee_bps", 0.0, 500.0
    )
    eff_top_n = (
        int(universe_top_n)
        if universe_top_n is not None
        else (int(cfg["universe_top_n"]) if cfg.get("universe_top_n") is not None else None)
    )
    eff_min_age_days = (
        float(min_listing_age_days)
        if min_listing_age_days is not None
        else float(cfg.get("min_listing_age_days", 0.0) or 0.0)
    )
    perp_fee_rate = float(taker_fee_bps) / 10_000.0
    spot_fee_rate = float(spot_fee_bps) / 10_000.0
    slip_rate = float(slippage_bps) / 10_000.0

    raw_tradable = cfg.get("tradable_symbols") or cfg.get("universe_symbols")
    tradable_set = (
        {str(s).strip().upper() for s in raw_tradable if str(s).strip()}
        if isinstance(raw_tradable, (list, tuple, set)) and len(raw_tradable) > 0
        else None
    )

    sym_data: dict[str, dict[str, Any]] = {}
    ts_to_syms: dict[int, list[tuple[str, int]]] = defaultdict(list)
    has_any_mark_basis = False

    for sym, df in sorted(market_ohlcv.items()):
        if tradable_set is not None and sym.upper() not in tradable_set:
            continue
        if df is None or len(df) < 3:
            continue
        ordered = df.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        if until_ms is not None:
            ordered = ordered[ordered["ts_ms"] < until_ms].reset_index(drop=True)
        if len(ordered) < 3:
            continue
        bar_sec = infer_bar_interval_sec(ordered)
        bar_ms = max(1_000, int(round(bar_sec * 1000.0)))
        fr_bar = _align_bar_funding(ordered, sym, funding_map, bar_ms)
        ann_fr_lag = compute_causal_funding_carry_signal(fr_bar, bar_sec=bar_sec, lookback_bars=lookback_bars)
        ts_arr = ordered["ts_ms"].to_numpy(dtype=np.int64)
        o_s = pd.to_numeric(ordered["open"], errors="coerce").astype(float)
        h_s = pd.to_numeric(ordered["high"], errors="coerce").fillna(o_s).astype(float)
        l_s = pd.to_numeric(ordered["low"], errors="coerce").fillna(o_s).astype(float)
        c_s = pd.to_numeric(ordered["close"], errors="coerce").astype(float)
        o_arr = o_s.to_numpy(dtype=float)
        h_arr = h_s.to_numpy(dtype=float)
        l_arr = l_s.to_numpy(dtype=float)
        c_arr = c_s.to_numpy(dtype=float)

        has_spot_hl = False
        if "spot_close" in ordered.columns and ordered["spot_close"].notna().any():
            has_any_mark_basis = True
            sc_s = pd.to_numeric(ordered["spot_close"], errors="coerce").fillna(c_s).astype(float)
            if "spot_open" in ordered.columns and ordered["spot_open"].notna().any():
                so_s = pd.to_numeric(ordered["spot_open"], errors="coerce").fillna(sc_s.shift(1)).fillna(sc_s).astype(float)
            else:
                so_s = sc_s.shift(1).fillna(sc_s).astype(float)
            if "spot_low" in ordered.columns and ordered["spot_low"].notna().any():
                has_spot_hl = True
                sl_s = pd.to_numeric(ordered["spot_low"], errors="coerce").fillna(sc_s).astype(float)
            else:
                sl_s = sc_s
            so_arr = so_s.to_numpy(dtype=float)
            sc_arr = sc_s.to_numpy(dtype=float)
            sl_arr = sl_s.to_numpy(dtype=float)
        elif "mark_close" in ordered.columns and ordered["mark_close"].notna().any():
            has_any_mark_basis = True
            sc_s = pd.to_numeric(ordered["mark_close"], errors="coerce").fillna(c_s).astype(float)
            if "mark_open" in ordered.columns and ordered["mark_open"].notna().any():
                so_s = pd.to_numeric(ordered["mark_open"], errors="coerce").fillna(sc_s.shift(1)).fillna(sc_s).astype(float)
            else:
                so_s = sc_s.shift(1).fillna(sc_s).astype(float)
            so_arr = so_s.to_numpy(dtype=float)
            sc_arr = sc_s.to_numpy(dtype=float)
            sl_arr = sc_arr
        else:
            so_arr = o_arr
            sc_arr = c_arr
            sl_arr = c_arr

        qv_24h_lag = compute_causal_bar_qv_24h_lag(ordered, bar_sec)
        sym_data[sym] = {
            "ts": ts_arr,
            "first_ts_ms": int(ts_arr[0]),
            "qv_24h_lag": qv_24h_lag,
            "open": o_arr,
            "high": h_arr,
            "low": l_arr,
            "close": c_arr,
            "spot_open": so_arr,
            "spot_low": sl_arr,
            "spot_close": sc_arr,
            "has_spot_hl": has_spot_hl,
            "fr": fr_bar,
            "ann_fr_lag": ann_fr_lag,
        }
        for idx, t_val in enumerate(ts_arr):
            ti = int(t_val)
            if since_ms is not None and ti < since_ms:
                continue
            if until_ms is not None and ti >= until_ms:
                continue
            ts_to_syms[ti].append((sym, idx))

    all_ts = sorted(ts_to_syms.keys())
    if not all_ts:
        empty_daily = build_daily_mtm_dataframe([], {}, initial_equity, benchmark_daily_rets=benchmark_daily_rets, warmup_end_ts_ms=warmup_end_ts_ms)
        summary = summarize_kernel_result([], empty_daily, initial_equity, [initial_equity], [initial_equity], 0.0, 0, 0, rf_annual_pct=rf_annual_pct)
        return {"sim_trades": [], "daily_mtm_df": empty_daily, **summary}

    eff_slots = max(1, min(max_positions, len(sym_data)))
    realized_equity = float(initial_equity)
    realized_eq_trace: list[float] = [realized_equity]
    worst_intraday_eq_trace: list[float] = [realized_equity]
    realized_daily_pnl: dict[str, float] = defaultdict(float)
    bar_mtm_rows: list[dict[str, Any]] = []
    open_pos: dict[str, dict[str, Any]] = {}
    last_close: dict[str, tuple[float, float]] = {}
    sim_trades: list[dict[str, Any]] = []
    trade_counter = 0
    total_turnover = 0.0

    def _close_carry(sym: str, pos: dict[str, Any], exit_ts: int, perp_px: float, spot_px: float, reason: str, charge_exit: bool = True) -> None:
        nonlocal realized_equity, trade_counter, total_turnover
        qty = float(pos["qty"])
        # Delta-neutral PnL: long spot + short perp = qty * ((spot_px - entry_spot) - (perp_px - entry_perp))
        gross_basis_pnl = qty * ((spot_px - float(pos["entry_spot"])) - (perp_px - float(pos["entry_perp"])))
        exit_cost = 0.0
        if charge_exit:
            spot_exit_ntl = qty * spot_px
            perp_exit_ntl = qty * perp_px
            exit_cost = spot_exit_ntl * (spot_fee_rate + slip_rate) + perp_exit_ntl * (perp_fee_rate + slip_rate)
            total_turnover += spot_exit_ntl + perp_exit_ntl
        tot_fee = float(pos["entry_fee"]) + exit_cost
        funding_acc = float(pos["funding_acc"])
        net_pnl = gross_basis_pnl - tot_fee + funding_acc

        realized_equity += gross_basis_pnl - exit_cost
        realized_daily_pnl[utc_day_str(exit_ts)] += net_pnl
        realized_eq_trace.append(realized_equity)
        trade_counter += 1
        sim_trades.append(
            {
                "trade_id": f"fc_{trade_counter:05d}",
                "symbol": sym,
                "direction": "SHORT",
                "arm_ts_ms": int(pos["open_ts_ms"]),
                "open_ts_ms": int(pos["open_ts_ms"]),
                "close_ts_ms": int(exit_ts),
                "entry_px": round(float(pos["entry_perp"]), 8),
                "exit_px": round(float(perp_px), 8),
                "qty": round(float(qty), 8),
                "notional_usd": round(float(qty * float(pos["entry_perp"])), 4),
                "rungs_filled": 1,
                "adds_count": 0,
                "mae_pct": round(float(pos["mae_pct"]), 4),
                "gross_pnl_usd": round(float(gross_basis_pnl), 6),
                "fee_usd": round(float(tot_fee), 6),
                "funding_usd": round(float(funding_acc), 6),
                "net_pnl_usd": round(float(net_pnl), 6),
                "exit_reason": reason,
            }
        )

    for ts_ms in all_ts:
        entries_cand: list[tuple[float, str, int, dict[str, Any]]] = []
        eligible_universe_syms = resolve_causal_bar_universe(
            ts_to_syms[ts_ms],
            sym_data,
            ts_ms,
            universe_top_n=eff_top_n,
            min_listing_age_days=eff_min_age_days,
        )
        # 1. Manage existing carry legs at open[t]
        for sym, idx in ts_to_syms[ts_ms]:
            sd = sym_data[sym]
            o_px = float(sd["open"][idx])
            c_px = float(sd["close"][idx])
            so_px = float(sd["spot_open"][idx])
            sc_px = float(sd["spot_close"][idx])
            fr = float(sd["fr"][idx])
            ann_lag = float(sd["ann_fr_lag"][idx])
            if np.isfinite(c_px) and c_px > 0.0 and np.isfinite(sc_px) and sc_px > 0.0:
                last_close[sym] = (c_px, sc_px)

            if sym in open_pos:
                pos = open_pos[sym]
                pos["bars_held"] += 1
                prev_c, prev_sc = last_close.get(sym, (float(pos["entry_perp"]), float(pos["entry_spot"])))
                eff_o = o_px if (np.isfinite(o_px) and o_px > 0.0) else prev_c
                eff_so = so_px if (np.isfinite(so_px) and so_px > 0.0) else prev_sc
                eff_c = c_px if (np.isfinite(c_px) and c_px > 0.0) else eff_o
                eff_sc = sc_px if (np.isfinite(sc_px) and sc_px > 0.0) else eff_so
                if pos["bars_held"] >= min_hold_bars and np.isfinite(ann_lag) and ann_lag < exit_ann_funding_pct:
                    _close_carry(sym, pos, ts_ms, eff_o, eff_so, "funding_below_exit_threshold", charge_exit=True)
                    del open_pos[sym]
                    continue
                # Settle exact funding cashflow at close[t] (Short Perp receives +fr * notional)
                if fr != 0.0 and np.isfinite(fr):
                    f_cf = float(pos["qty"]) * eff_c * fr
                    pos["funding_acc"] += f_cf
                    realized_equity += f_cf
                cur_basis_pnl = float(pos["qty"]) * ((eff_sc - float(pos["entry_spot"])) - (eff_c - float(pos["entry_perp"])))
                cur_net = cur_basis_pnl + float(pos["funding_acc"]) - float(pos["entry_fee"])
                pos["mae_pct"] = max(float(pos["mae_pct"]), max(0.0, (-cur_net / max(float(pos["open_equity"]), 1e-12)) * 100.0))
            else:
                if eligible_universe_syms is not None and sym not in eligible_universe_syms:
                    continue
                if np.isfinite(ann_lag) and ann_lag >= entry_ann_funding_pct:
                    entries_cand.append((-ann_lag, sym, idx, sd))

        # 2. Enter new carry positions strictly at open[t] ranked by highest lagged funding
        if realized_equity > 1.0 and entries_cand and len(open_pos) < eff_slots:
            entries_cand.sort(key=lambda x: (x[0], x[1]))
            entry_open_eq = realized_equity
            for _, sym, idx, sd in entries_cand:
                if len(open_pos) >= eff_slots or realized_equity <= 1.0:
                    break
                o_px = float(sd["open"][idx])
                c_px = float(sd["close"][idx])
                so_px = float(sd["spot_open"][idx])
                sc_px = float(sd["spot_close"][idx])
                fr = float(sd["fr"][idx])
                if not (np.isfinite(o_px) and o_px > 0.0 and np.isfinite(so_px) and so_px > 0.0):
                    continue
                slot_ntl = entry_open_eq * (perp_notional_pct_equity / float(eff_slots))
                qty = slot_ntl / o_px
                # Realistic double-leg entry fee + slippage (Spot + Perp) on actual leg notionals
                spot_entry_ntl = qty * so_px
                perp_entry_ntl = qty * o_px
                entry_cost = spot_entry_ntl * (spot_fee_rate + slip_rate) + perp_entry_ntl * (perp_fee_rate + slip_rate)
                realized_equity -= entry_cost
                total_turnover += spot_entry_ntl + perp_entry_ntl
                pos_obj = {
                    "qty": qty,
                    "entry_perp": o_px,
                    "entry_spot": so_px,
                    "open_equity": entry_open_eq,
                    "open_ts_ms": ts_ms,
                    "entry_fee": entry_cost,
                    "funding_acc": 0.0,
                    "bars_held": 0,
                    "mae_pct": (entry_cost / max(entry_open_eq, 1e-12)) * 100.0,
                }
                eff_c = c_px if (np.isfinite(c_px) and c_px > 0.0) else o_px
                eff_sc = sc_px if (np.isfinite(sc_px) and sc_px > 0.0) else so_px
                if fr != 0.0 and np.isfinite(fr):
                    f_cf = qty * eff_c * fr
                    pos_obj["funding_acc"] += f_cf
                    realized_equity += f_cf
                cur_basis_pnl = qty * ((eff_sc - so_px) - (eff_c - o_px))
                cur_net = cur_basis_pnl + float(pos_obj["funding_acc"]) - entry_cost
                pos_obj["mae_pct"] = max(float(pos_obj["mae_pct"]), max(0.0, (-cur_net / max(entry_open_eq, 1e-12)) * 100.0))
                open_pos[sym] = pos_obj

        # 3. Record bar-level EOD MTM & intrabar spot-perp basis drawdown when real spot OHLC exists
        close_float = 0.0
        worst_basis_float = 0.0
        gross_exp = 0.0
        bar_idx_map = {sym: idx for sym, idx in ts_to_syms[ts_ms]}
        for sym, pos in open_pos.items():
            c_px, sc_px = last_close.get(sym, (float(pos["entry_perp"]), float(pos["entry_spot"])))
            qty = float(pos["qty"])
            c_basis = qty * ((sc_px - float(pos["entry_spot"])) - (c_px - float(pos["entry_perp"])))
            close_float += c_basis
            sd = sym_data.get(sym)
            b_idx = bar_idx_map.get(sym)
            if sd is not None and b_idx is not None and sd.get("has_spot_hl"):
                ph_px = float(sd["high"][b_idx])
                sl_px = float(sd["spot_low"][b_idx])
                if np.isfinite(ph_px) and ph_px > 0.0 and np.isfinite(sl_px) and sl_px > 0.0:
                    w_basis = qty * ((sl_px - float(pos["entry_spot"])) - (ph_px - float(pos["entry_perp"])))
                    worst_basis_float += min(c_basis, w_basis)
                    w_net = w_basis + float(pos["funding_acc"]) - float(pos["entry_fee"])
                    pos["mae_pct"] = max(float(pos["mae_pct"]), max(0.0, (-w_net / max(float(pos["open_equity"]), 1e-12)) * 100.0))
                else:
                    worst_basis_float += c_basis
            else:
                worst_basis_float += c_basis
            gross_exp += qty * c_px + qty * sc_px
        mtm_eq = realized_equity + close_float
        worst_intraday_eq_trace.append(min(mtm_eq, realized_equity + worst_basis_float, realized_equity))
        bar_mtm_rows.append(
            {
                "ts_ms": ts_ms,
                "mtm_equity": mtm_eq,
                "active_positions_count": len(open_pos),
                "gross_exposure_pct": (gross_exp / max(mtm_eq, 1.0)) * 100.0,
                "cash_regime_on": len(open_pos) == 0,
            }
        )

    final_ts = all_ts[-1]
    for sym in sorted(list(open_pos.keys())):
        pos = open_pos.pop(sym)
        c_px, sc_px = last_close.get(sym, (float(pos["entry_perp"]), float(pos["entry_spot"])))
        _close_carry(sym, pos, final_ts, c_px, sc_px, "end_of_window", charge_exit=False)

    extra_warnings: list[str] = []
    if not has_any_mark_basis:
        extra_warnings.append("SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED")

    daily_df = build_daily_mtm_dataframe(
        bar_mtm_rows,
        realized_daily_pnl,
        initial_equity,
        benchmark_daily_rets=benchmark_daily_rets,
        warmup_end_ts_ms=warmup_end_ts_ms,
    )
    summary = summarize_kernel_result(
        sim_trades=sim_trades,
        daily_df=daily_df,
        initial_equity=initial_equity,
        realized_equity_trace=realized_eq_trace,
        worst_intraday_equity_trace=worst_intraday_eq_trace,
        total_turnover_usd=total_turnover,
        start_ts_ms=all_ts[0],
        end_ts_ms=all_ts[-1],
        benchmark_daily_rets=benchmark_daily_rets,
        extra_warnings=extra_warnings,
        rf_annual_pct=rf_annual_pct,
    )
    return {
        "sim_trades": sim_trades,
        "daily_mtm_df": daily_df,
        **summary,
    }
