"""Unified ingestion entrypoint with automatic venue/format detection, MTF context & era slicing."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from rea_quant.forensics.changepoint import detect_structural_changepoint
from rea_quant.ingest.binance_copy import fetch_binance_copy_portfolio, load_binance_copy_dir
from rea_quant.ingest.csv_adapters import load_csv_ledger
from rea_quant.ingest.hyperliquid import fetch_hyperliquid_wallet, load_hyperliquid_dir
from rea_quant.ingest.market_data import (
    CausalUniversePanel,
    _tf_to_ms,
    build_causal_universe_mask,
    build_causal_universe_panel,
    fetch_market_data_for_bundle,
    fetch_market_data_standalone,
    infer_bar_interval_sec,
    load_local_market_context,
    load_local_market_dir,
    lookup_market_df,
    parse_timestamp_ms,
    resample_ohlcv_causal,
    validate_causal_universe,
)
from rea_quant.ingest.okx_copy import fetch_okx_copy_trader, load_okx_copy_dir
from rea_quant.ingest.polymarket import fetch_polymarket_wallet, load_polymarket_dir
from rea_quant.schema import LedgerBundle


def _enrich_position_only_implied_fee_funding(bundle: LedgerBundle) -> None:
    """Estimate implied fee & funding drag on position-only ledgers when OHLCV has `funding_rate`."""
    if bundle.fills or not bundle.market_ohlcv:
        return
    rt_fee_bps_list: list[float] = []
    tot_imp_funding = 0.0
    tot_imp_fee = 0.0
    matched = 0
    for p in bundle.positions:
        if p.close_ts_ms is None or p.implied_total_cost_quote is None or p.peak_notional_usd <= 0:
            continue
        df = lookup_market_df(bundle.market_ohlcv, p.canonical_symbol, p.raw_symbol)
        if df is None or "funding_rate" not in df.columns:
            continue
        sub = df[(df["ts_ms"] > p.open_ts_ms) & (df["ts_ms"] <= p.close_ts_ms)]
        if sub.empty:
            continue
        fr = sub["funding_rate"].dropna()
        nz = sub.loc[fr.index]
        # Funding paid by LONG when rate > 0, received by SHORT when rate > 0
        funding_cost = float((nz["funding_rate"] * nz["close"] * p.total_exit_qty * p.signed_dir).sum())
        imp_fee = p.implied_total_cost_quote - funding_cost
        p.total_funding_quote = -funding_cost
        p.total_fees_quote = max(0.0, imp_fee)
        tot_imp_funding += -funding_cost
        tot_imp_fee += max(0.0, imp_fee)
        if imp_fee > -1e-6 and p.total_exit_qty > 0 and p.avg_entry_price > 0:
            ntl = p.total_exit_qty * p.avg_entry_price
            rt_fee_bps_list.append((imp_fee / ntl) * 10_000.0)
            matched += 1
    if matched >= 5:
        med_bps = float(np.median(rt_fee_bps_list))
        role = "MAKER_IMPLIED" if med_bps <= 5.5 else ("TAKER_IMPLIED" if med_bps >= 7.5 else "MIXED_IMPLIED")
        bundle.metadata["implied_cost_forensics"] = {
            "matched_positions": matched,
            "implied_funding_usd": round(tot_imp_funding, 2),
            "implied_fees_usd": round(tot_imp_fee, 2),
            "implied_fee_rt_bps_median": round(med_bps, 2),
            "implied_execution_role": role,
        }


def _compute_nav_series_mdd(values: list[float]) -> float | None:
    """Compute peak-to-trough max drawdown (negative decimal, e.g. -0.40) on a positive NAV/index series."""
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    if len(clean) < 2:
        return None
    peak = clean[0]
    worst = 0.0
    for v in clean[1:]:
        if v > peak:
            peak = v
        if peak > 1e-12:
            dd = (max(0.0, v) - peak) / peak
            if dd < worst:
                worst = dd
    return float(worst)


def _compute_pre_era_tail_risk(
    bundle: LedgerBundle,
    since_ms: int,
    until_ms: int | None = None,
) -> dict[str, Any]:
    """Compute pre-era tail risk strictly from records `< until_ms` BEFORE slicing `since_ms` (`RFC-BOTNESS-UI-TERMINAL-06`).

    Anti-lookahead invariant:
    - NEVER inspects any position, equity point, or chart point with timestamp `>= until_ms`!
    """
    pre_rets: list[float] = []
    for p in bundle.positions:
        if int(p.open_ts_ms) >= since_ms:
            continue
        if until_ms is not None and int(p.open_ts_ms) >= until_ms:
            continue
        is_closed = (p.close_ts_ms is not None) or (p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED"))
        if not is_closed:
            continue
        if until_ms is not None and p.close_ts_ms is not None and int(p.close_ts_ms) >= until_ms:
            continue
        ret_val: float | None = None
        if p.return_pct_unlev is not None and np.isfinite(float(p.return_pct_unlev)):
            ret_val = float(p.return_pct_unlev)
        elif p.peak_notional_usd and float(p.peak_notional_usd) > 1e-9:
            ret_val = float(p.net_pnl_quote) / float(p.peak_notional_usd)
        if ret_val is not None:
            pre_rets.append(ret_val)
    worst_pos_ret = min(pre_rets) if pre_rets else None

    # Full-history `< until_ms` MTM MDD across equity_curve, platform_charts & hl_portfolio
    mdd_candidates: list[float] = []

    eq_pts = [
        e for e in bundle.equity_curve if (until_ms is None or int(e.timestamp_ms) < until_ms)
    ]
    eq_pts.sort(key=lambda e: int(e.timestamp_ms))
    twr_vals = [float(e.twr_index) for e in eq_pts if e.twr_index is not None and np.isfinite(float(e.twr_index)) and float(e.twr_index) > 0]
    eq_mdd = _compute_nav_series_mdd(twr_vals)
    if eq_mdd is None:
        usd_vals = [float(e.equity_usd) for e in eq_pts if e.equity_usd is not None and np.isfinite(float(e.equity_usd)) and float(e.equity_usd) > 0]
        eq_mdd = _compute_nav_series_mdd(usd_vals)
    if eq_mdd is not None:
        mdd_candidates.append(eq_mdd)

    pcharts = (bundle.metadata or {}).get("platform_charts") or {}
    if isinstance(pcharts, dict):
        for ckey, series in pcharts.items():
            if not isinstance(series, list) or len(series) < 2:
                continue
            if "ROI" not in str(ckey).upper():
                continue
            c_pts: list[tuple[int, float]] = []
            for pt in series:
                if not isinstance(pt, dict):
                    continue
                t_raw = pt.get("dateTime") if pt.get("dateTime") is not None else pt.get("ts_ms")
                v_raw = pt.get("value")
                if t_raw is None or v_raw is None:
                    continue
                t_i = int(t_raw)
                if until_ms is not None and t_i >= until_ms:
                    continue
                c_pts.append((t_i, 1.0 + float(v_raw) / 100.0))
            if len(c_pts) >= 2:
                c_pts.sort(key=lambda x: x[0])
                cm = _compute_nav_series_mdd([v for _, v in c_pts])
                if cm is not None:
                    mdd_candidates.append(cm)

    hl_port = (bundle.metadata or {}).get("hl_portfolio")
    if isinstance(hl_port, list):
        for entry in hl_port:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
                avh = entry[1].get("accountValueHistory") or []
                h_pts: list[tuple[int, float]] = []
                for row in avh:
                    if isinstance(row, (list, tuple)) and len(row) >= 2:
                        t_i = int(row[0])
                        if until_ms is not None and t_i >= until_ms:
                            continue
                        h_pts.append((t_i, float(row[1])))
                if len(h_pts) >= 2:
                    h_pts.sort(key=lambda x: x[0])
                    hm = _compute_nav_series_mdd([v for _, v in h_pts])
                    if hm is not None:
                        mdd_candidates.append(hm)

    full_hist_mdd = min(mdd_candidates) if mdd_candidates else None
    triggered = bool(
        (worst_pos_ret is not None and worst_pos_ret <= -0.50)
        or (full_hist_mdd is not None and full_hist_mdd <= -0.35)
    )
    return {
        "since_ts_ms": int(since_ms),
        "until_ts_ms": int(until_ms) if until_ms is not None else None,
        "pre_era_closed_positions": len(pre_rets),
        "pre_era_worst_pos_return": round(worst_pos_ret, 4) if worst_pos_ret is not None else None,
        "full_history_mtm_mdd": round(full_hist_mdd, 4) if full_hist_mdd is not None else None,
        "triggered": triggered,
    }


def slice_ledger_bundle(
    bundle: LedgerBundle,
    since_ms: int | None = None,
    until_ms: int | None = None,
) -> LedgerBundle:
    """Slice a LedgerBundle to half-open `[since_ms, until_ms)` while preserving pre-`since` warmup bars.

    Anti-lookahead invariant:
    - Computes `pre_era_tail_risk` strictly from records `< until_ms` BEFORE discarding `< since_ms` records.
    - Positions, fills, cashflows, and equity points are filtered strictly to `[since_ms, until_ms)`.
    - Market OHLCV/MTF/funding/OI keep ALL pre-`since_ms` bars intact for indicator warmup.
    - Whenever `until_ms` is supplied, ALL market series & platform charts are strictly truncated `< until_ms`
      (and MTF bars requiring `ts_ms + tf_ms <= until_ms`) so zero future holdout bars can leak into features or CV!
    """
    if since_ms is None and until_ms is None:
        return bundle

    if since_ms is not None:
        bundle.metadata["pre_era_tail_risk"] = _compute_pre_era_tail_risk(
            bundle, since_ms=int(since_ms), until_ms=until_ms
        )

    def _in_win(ts: int) -> bool:
        if since_ms is not None and ts < since_ms:
            return False
        if until_ms is not None and ts >= until_ms:
            return False
        return True

    bundle.positions = [p for p in bundle.positions if _in_win(int(p.open_ts_ms))]
    bundle.fills = [f for f in bundle.fills if _in_win(int(f.timestamp_ms))]
    bundle.cashflows = [c for c in bundle.cashflows if _in_win(int(c.timestamp_ms))]
    bundle.equity_curve = [e for e in bundle.equity_curve if _in_win(int(e.timestamp_ms))]
    if bundle.sibling_positions:
        bundle.sibling_positions = [p for p in bundle.sibling_positions if _in_win(int(p.open_ts_ms))]

    # Recompute reconcile_summary counts strictly on surviving sliced positions (`G-06`, shallow copy preserves venue flags)
    raw_rec = bundle.metadata.get("reconcile_summary")
    if isinstance(raw_rec, dict):
        rec = dict(raw_rec)
        surviving_ids = {p.round_trip_id for p in bundle.positions}
        n_pos = len(bundle.positions)
        covered_n = sum(1 for p in bundle.positions if bool(p.reconciled_fills) or p.entry_mode != "UNCOVERED")
        uncovered_n = n_pos - covered_n

        orig_residuals = rec.get("residuals")
        orig_res_ids = {
            str(r.get("round_trip_id"))
            for r in (orig_residuals or [])
            if isinstance(r, dict) and r.get("round_trip_id") is not None
        }
        full_rec_n = 0
        for p in bundle.positions:
            if p.reconciled_fills:
                e_qty = sum(f.qty for f in p.entry_fills)
                x_qty = sum(f.qty for f in p.exit_fills)
                ref_qty = max(p.total_exit_qty, p.max_qty, 1e-12)
                e_gap = abs(e_qty - ref_qty)
                x_gap = abs(x_qty - p.total_exit_qty)
                if (e_gap <= max(1e-6, ref_qty * 1e-4)) and (x_gap <= max(1e-6, ref_qty * 1e-4)):
                    full_rec_n += 1
            elif p.entry_mode != "UNCOVERED":
                is_still_active = p.status in ("OPEN", "PARTIALLY_CLOSED") or p.close_ts_ms is None
                if (
                    not is_still_active
                    and "partial_order_reconciliation" not in p.flags
                    and p.round_trip_id not in orig_res_ids
                ):
                    full_rec_n += 1

        trunc_books_n = sum(1 for p in bundle.positions if "mid_position_truncated_open" in p.flags)

        if "total_positions" in rec:
            rec["total_positions"] = n_pos
        if "covered_positions" in rec:
            rec["covered_positions"] = covered_n
        if "uncovered_positions" in rec:
            rec["uncovered_positions"] = uncovered_n
        if "fully_reconciled_positions" in rec:
            rec["fully_reconciled_positions"] = full_rec_n
        if "positions_count" in rec:
            rec["positions_count"] = n_pos
        if "mid_position_truncated_books" in rec:
            rec["mid_position_truncated_books"] = trunc_books_n
        if isinstance(orig_residuals, list):
            kept_residuals = [
                r
                for r in orig_residuals
                if isinstance(r, dict) and r.get("round_trip_id") in surviving_ids
            ]
            rec["residuals"] = kept_residuals
            if "residuals_count" in rec or kept_residuals:
                rec["residuals_count"] = len(kept_residuals)
        elif "residuals_count" in rec and n_pos == 0:
            rec["residuals_count"] = 0
        bundle.metadata["reconcile_summary"] = rec

    if until_ms is not None:
        pcharts = bundle.metadata.get("platform_charts")
        if isinstance(pcharts, dict):
            trunc_charts: dict[str, list[dict[str, Any]]] = {}
            for ck, series in pcharts.items():
                if isinstance(series, list):
                    trunc_charts[ck] = [
                        pt
                        for pt in series
                        if isinstance(pt, dict)
                        and (pt.get("dateTime") is not None or pt.get("ts_ms") is not None)
                        and int(pt.get("dateTime") if pt.get("dateTime") is not None else pt.get("ts_ms")) < until_ms
                    ]
            bundle.metadata["platform_charts"] = trunc_charts
        for sym, df in list(bundle.market_ohlcv.items()):
            if df is not None and not df.empty and "ts_ms" in df.columns:
                if df.attrs.get("series_type") == "probability_curve" or len(df) < 2:
                    sub = df[df["ts_ms"] < until_ms].reset_index(drop=True)
                else:
                    bar_ms = max(1_000, int(round(infer_bar_interval_sec(df) * 1000.0)))
                    sub = df[(df["ts_ms"] < until_ms) & ((df["ts_ms"] + bar_ms - 1) <= until_ms)].reset_index(drop=True)
                sub.attrs.update(df.attrs)
                bundle.market_ohlcv[sym] = sub
        for key, df in list(bundle.market_1s.items()):
            if df is not None and not df.empty and "ts_ms" in df.columns:
                sub = df[df["ts_ms"] < until_ms].reset_index(drop=True)
                sub.attrs.update(df.attrs)
                bundle.market_1s[key] = sub
        for tf, tf_map in list(bundle.market_ohlcv_mtf.items()):
            tf_ms = _tf_to_ms(tf)
            for sym, df in list(tf_map.items()):
                if df is not None and not df.empty and "ts_ms" in df.columns:
                    # Strictly completed HTF bars closing <= until_ms (zero forming-bar leakage!)
                    sub = df[(df["ts_ms"] < until_ms) & ((df["ts_ms"] + tf_ms) <= until_ms)].reset_index(drop=True)
                    sub.attrs.update(df.attrs)
                    tf_map[sym] = sub
        for sym, fdf in list(bundle.market_funding.items()):
            if fdf is not None and not fdf.empty and "funding_time_ms" in fdf.columns:
                bundle.market_funding[sym] = fdf[fdf["funding_time_ms"] < until_ms].reset_index(drop=True)
        for sym, oidf in list(bundle.market_oi.items()):
            if oidf is not None and not oidf.empty and "ts_ms" in oidf.columns:
                sub = oidf[oidf["ts_ms"] < until_ms].reset_index(drop=True)
                sub.attrs.update(oidf.attrs)
                bundle.market_oi[sym] = sub

    return bundle


def _populate_mtf_context(bundle: LedgerBundle, mtf: str) -> None:
    """Resolve `mtf` option (`auto|none|<csv_tfs>`) by filtering or causally resampling primary OHLCV."""
    mode = (mtf or "auto").strip().lower()
    if mode == "none":
        bundle.market_ohlcv_mtf.clear()
        return
    if not bundle.market_ohlcv:
        return

    if mode == "auto":
        # Keep any pre-loaded MTF subdirs; if primary is <=1h and no HTFs loaded, lazily resample on demand in observability
        return

    req_tfs = [t.strip().lower() for t in mode.split(",") if t.strip()]
    for tf in req_tfs:
        tf_ms = _tf_to_ms(tf)
        tf_bucket = bundle.market_ohlcv_mtf.setdefault(tf, {})
        for sym, df in bundle.market_ohlcv.items():
            if sym in tf_bucket or df is None or df.empty:
                continue
            if df.attrs.get("series_type") == "probability_curve":
                continue
            src_ms = int(round(infer_bar_interval_sec(df) * 1000.0))
            if tf_ms > src_ms:
                resamp = resample_ohlcv_causal(df, tf)
                if not resamp.empty:
                    tf_bucket[sym] = resamp


def load_ledger(
    input_path: str | Path,
    name: str | None = None,
    sibling_path: str | Path | None = None,
    market_dir: str | Path | None = None,
    initial_balance_usd: float | None = None,
    since: str | int | None = None,
    until: str | int | None = None,
    era: str = "all",
    mtf: str = "auto",
    benchmarks: str = "auto",
    enforce_manifest_cutoff: bool = True,
) -> LedgerBundle:
    """Auto-detect venue format, load canonical LedgerBundle + market context, and apply causal era slicing."""
    p = Path(input_path)
    if not p.exists():
        raise FileNotFoundError(f"Input path does not exist: {p}")

    if p.is_file() and p.suffix.lower() == ".csv":
        bundle = load_csv_ledger(p, name=name, initial_balance_usd=initial_balance_usd)
    elif p.is_dir():
        if (p / "hl_fills.json").exists():
            bundle = load_hyperliquid_dir(p, name=name)
        elif (p / "okx_positions.json").exists() or (p / "okx_meta.json").exists():
            bundle = load_okx_copy_dir(p, name=name)
        elif (p / "poly_activity.json").exists():
            bundle = load_polymarket_dir(p, name=name)
        elif (p / "positions.json").exists() or (p / "orders.json").exists():
            bundle = load_binance_copy_dir(p, name=name, sibling_path=sibling_path)
        elif (p / "ledger.sqlite").exists():
            from rea_quant.store import load_ledger_sqlite

            bundle = load_ledger_sqlite(p, name=name)
        else:
            csvs = sorted(p.glob("*.csv"))
            if csvs:
                bundle = load_csv_ledger(csvs[0], name=name, initial_balance_usd=initial_balance_usd)
            else:
                raise ValueError(f"Unrecognized ledger directory format: {p}")
    else:
        raise ValueError(f"Unsupported input file type: {p}")

    # Load optional local OHLCV / 1s / MTF / funding / OI / manifest market context
    mdir = Path(market_dir) if market_dir else (p / "market" if p.is_dir() and (p / "market").exists() else None)
    if mdir and mdir.exists():
        raw_files = [
            f
            for f in mdir.rglob("*")
            if f.is_file() and f.name.lower().endswith((".parquet", ".csv", ".csv.gz", ".json"))
        ]
        ctx = load_local_market_context(mdir, enforce_manifest_cutoff=enforce_manifest_cutoff)
        ohlcv = ctx["ohlcv"]
        bars_1s = ctx["bars_1s"]
        bundle.market_ohlcv.update(ohlcv)
        bundle.market_1s.update(bars_1s)
        for tf_k, tf_map in ctx["ohlcv_mtf"].items():
            bundle.market_ohlcv_mtf.setdefault(tf_k, {}).update(tf_map)
        bundle.market_funding.update(ctx["funding"])
        bundle.market_oi.update(ctx["oi"])
        if ctx["manifest"]:
            bundle.market_manifest.update(ctx["manifest"])

        bar_intervals = {sym: infer_bar_interval_sec(df) for sym, df in ohlcv.items()}
        bundle.metadata["market_data_summary"] = {
            "market_dir": str(mdir),
            "files_scanned": len(raw_files),
            "ohlcv_symbols_loaded": len(ohlcv),
            "bars_1s_loaded": len(bars_1s),
            "mtf_loaded": {k: len(v) for k, v in bundle.market_ohlcv_mtf.items()},
            "funding_symbols_loaded": len(bundle.market_funding),
            "oi_symbols_loaded": len(bundle.market_oi),
            "median_bar_interval_sec": float(np.median(list(bar_intervals.values()))) if bar_intervals else None,
        }
        if raw_files and not ohlcv and not bars_1s:
            msg = f"[rea-quant warning] Market directory `{mdir}` contains {len(raw_files)} file(s) but 0 OHLCV/price series were loaded."
            bundle.metadata.setdefault("market_data_warnings", []).append(msg)
            print(msg, file=sys.stderr)
        _enrich_position_only_implied_fee_funding(bundle)

    bundle.metadata["mtf_spec"] = mtf
    bundle.metadata["benchmarks_spec"] = benchmarks

    # Resolve explicit --since / --until and optional causal --era changepoint slicing
    since_ms = parse_timestamp_ms(since)
    until_ms = parse_timestamp_ms(until)
    era_mode = (era or "all").strip().lower()
    if era_mode not in ("all", "auto-post-break", "pre-break"):
        raise ValueError(f"Unsupported era mode: {era}. Expected one of: all, auto-post-break, pre-break")

    era_info: dict[str, object] = {
        "requested_era": era_mode,
        "requested_since_ms": since_ms,
        "requested_until_ms": until_ms,
        "applied": False,
        "underpowered_post_break_slice": False,
        "warnings": [],
    }
    if era_mode in ("auto-post-break", "pre-break"):
        cp = detect_structural_changepoint(bundle.positions, until_ms=until_ms)
        era_info["changepoint"] = cp
        if cp.get("detected"):
            break_ts = int(cp["optimal_break_ts_ms"])
            if era_mode == "auto-post-break":
                eff_since = max(since_ms, break_ts) if since_ms is not None else break_ts
                post_n = sum(
                    1
                    for pos in bundle.positions
                    if pos.open_ts_ms >= eff_since and (until_ms is None or pos.open_ts_ms < until_ms)
                )
                since_ms = eff_since
                era_info["applied"] = True
                era_info["post_break_positions"] = post_n
                if post_n < 40:
                    era_info["underpowered_post_break_slice"] = True
                    era_info["warnings"] = ["UNDERPOWERED_POST_BREAK_SLICE"]
            elif era_mode == "pre-break":
                until_ms = min(until_ms, break_ts) if until_ms is not None else break_ts
                era_info["applied"] = True

    if since_ms is not None or until_ms is not None:
        pre_n = len(bundle.positions)
        slice_ledger_bundle(bundle, since_ms=since_ms, until_ms=until_ms)
        era_info["effective_since_ms"] = since_ms
        era_info["effective_until_ms"] = until_ms
        era_info["positions_before_slice"] = pre_n
        era_info["positions_after_slice"] = len(bundle.positions)
        era_info["applied"] = True

    if era_info["applied"] or era_mode != "all":
        bundle.metadata["era_slice"] = era_info

    # Populate / filter MTF after truncation so resampled bars NEVER see >= until_ms!
    _populate_mtf_context(bundle, mtf)
    return bundle


__all__ = [
    "load_ledger",
    "slice_ledger_bundle",
    "fetch_binance_copy_portfolio",
    "fetch_hyperliquid_wallet",
    "fetch_okx_copy_trader",
    "fetch_polymarket_wallet",
    "fetch_market_data_for_bundle",
    "fetch_market_data_standalone",
    "load_binance_copy_dir",
    "load_hyperliquid_dir",
    "load_okx_copy_dir",
    "load_polymarket_dir",
    "load_csv_ledger",
    "load_local_market_dir",
    "load_local_market_context",
    "CausalUniversePanel",
    "build_causal_universe_mask",
    "build_causal_universe_panel",
    "validate_causal_universe",
    "resample_ohlcv_causal",
    "parse_timestamp_ms",
    "infer_bar_interval_sec",
    "lookup_market_df",
]
