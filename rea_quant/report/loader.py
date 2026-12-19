"""Disk-direct strategy package & batch audit loader for offline HTML dashboards (`v0.7.0`)."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rea_quant.reverse.kernels import compute_max_drawdown_pct, compute_quarterly_stability
from rea_quant.reverse.stats_lockbox import TOOL_PRIMITIVE_GAP_CODES, compute_batch_dsr


BARRIER_CATALOG: dict[str, tuple[str, str]] = {
    "L2_QUEUE_PRIORITY_MAKER_BARRIER": (
        "L2/L3 盘口排队优先级做市壁垒",
        "Requires co-located L2/L3 orderbook depth & queue-position fill simulator unavailable in OHLCV.",
    ),
    "OPTIONS_SURFACE_DATA_BARRIER": (
        "期权隐波曲面 / 希腊字母数据壁垒",
        "Requires historical options chain bid/ask, IV surface, DVOL/skew & dealer GEX feeds.",
    ),
    "VIP_REBATE_DEPENDENCY_BARRIER": (
        "机构 VIP 手续费返佣依赖壁垒",
        "Positive expectancy relies on institutional maker rebates (>=15% of PnL) unavailable to retail tiers.",
    ),
    "EXTERNAL_FEED_BARRIER": (
        "外部专有/跨所实时数据源壁垒",
        "Requires paid off-venue odds, news, cross-exchange latency arbitrage, or proprietary oracle feeds.",
    ),
    "CROSS_VENUE_LATENCY_BARRIER": (
        "跨交易所低延迟套利壁垒",
        "Requires simultaneous multi-venue orderbook routing, inventory pre-funding, and millisecond execution.",
    ),
    "SUB_MINUTE_LATENCY_BARRIER": (
        "亚分钟级高频延迟/逐笔数据需求",
        "Requires 1s/tick aggTrades & websocket microstructure data (~0.5–1.5 GB/month).",
    ),
    "COARSE_BAR_RESOLUTION_MISMATCH": (
        "K 线周期与真实持仓分辨率不匹配",
        "Strategy executes on finer bars than the coarse local OHLCV bars; fetch matching finer OHLCV bars.",
    ),
    "MISSING_REQUIRED_DATA": (
        "缺失必要本地历史行情/扩展数据",
        "Missing local OHLCV, spot legs, funding, or multi-asset universe data needed for causal replay.",
    ),
    "HIDDEN_PRE_ERA_TAIL_RISK": (
        "切分前历史隐藏尾部爆仓风险",
        "Pre-era history before `--since`/`--era` slice contains severe tail loss (<= -50% trade or <= -35% MDD).",
    ),
    "DISCRETIONARY_OR_UNOBSERVABLE_STRATEGY": (
        "主观 discretionary / 不可观测策略拒止",
        "No deterministic mechanical formula or causal bar-level signal; do not fabricate rules.",
    ),
    "UNSUPPORTED_KERNEL_PRIMITIVE": (
        "工具内核原语边界（非机构壁垒）",
        "Retail OHLCV indicator/rule is outside the 5 built-in kernels; requires custom causal script rather than institutional infra.",
    ),
    "UNSUPPORTED_KERNEL_INDICATOR_BARRIER": (
        "工具内置指标边界（非机构壁垒）",
        "Retail OHLCV indicator/rule is outside the 5 built-in kernels; requires custom causal script rather than institutional infra.",
    ),
}


def _safe_read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        return df if not df.empty else None
    except Exception:
        return None


def _find_rep_dir(root: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        p = root / name
        if p.is_dir() and (p / "replication_report.json").exists():
            return p
    return None


def _enrich_replication_block(
    rep_dir: Path | None,
    rf_annual_pct: float = 4.0,
) -> dict[str, Any] | None:
    """Load one replication directory (DEV or Virgin) and enrich Rf-excess / post-warmup metrics."""
    if rep_dir is None:
        return None
    rep_doc = _safe_read_json(rep_dir / "replication_report.json")
    if not isinstance(rep_doc, dict):
        return None

    daily_df = _safe_read_csv(rep_dir / "daily_mtm_equity.csv")
    sim_trades = _safe_read_json(rep_dir / "sim_trades.json")
    if not isinstance(sim_trades, list):
        sim_trades = []

    hl = dict(rep_doc.get("headline") or {})
    win = dict(rep_doc.get("window") or {})
    warnings = list(rep_doc.get("warnings") or [])
    dsr = dict(rep_doc.get("dsr") or {})
    quarterly = list(rep_doc.get("quarterly_stability") or [])

    rf_ann = float(rf_annual_pct)
    rf_daily = ((1.0 + rf_ann / 100.0) ** (1.0 / 365.0) - 1.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0
    log_rf_daily = (math.log(max(1.0 + rf_ann / 100.0, 1e-9)) / 365.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0

    # Recompute / enrich excess metrics from daily_mtm_equity.csv so both v0.6.0 & custom --rf-pct stay exact
    if daily_df is not None and not daily_df.empty and "daily_mtm_ret" in daily_df.columns:
        work = daily_df.copy()
        if "is_warmup" in work.columns:
            warm_mask = work["is_warmup"].astype(bool)
            eff_df = work[~warm_mask].reset_index(drop=True)
            warm_df = work[warm_mask]
            init_eq = float(work["mtm_equity"].iloc[0]) / max(1.0 + float(work["daily_mtm_ret"].iloc[0]), 1e-9)
            start_eq_eff = float(warm_df["mtm_equity"].iloc[-1]) if not warm_df.empty else init_eq
        else:
            eff_df = work.reset_index(drop=True)
            first_ret = float(work["daily_mtm_ret"].iloc[0]) if pd.notna(work["daily_mtm_ret"].iloc[0]) else 0.0
            first_eq = float(work["mtm_equity"].iloc[0])
            start_eq_eff = first_eq / max(1.0 + first_ret, 1e-9) if abs(first_ret) < 0.99 else first_eq

        rets = pd.to_numeric(eff_df["daily_mtm_ret"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        eff_days = int(len(eff_df))
        win.setdefault("effective_eval_days", eff_days)
        sd = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
        sharpe_ann = float(np.mean(rets) / sd * math.sqrt(365.0)) if (len(rets) >= 2 and sd > 1e-12) else 0.0
        ann_vol_pct = float(sd * math.sqrt(365.0) * 100.0) if len(rets) >= 2 else 0.0

        if len(rets) >= 2:
            ex_rets = rets - rf_daily
            sd_ex = float(np.std(ex_rets, ddof=1))
            sharpe_ex = float(np.mean(ex_rets) / sd_ex * math.sqrt(365.0)) if sd_ex > 1e-12 else 0.0
            log_ex = np.log(np.maximum(1.0 + rets, 1e-9)) - log_rf_daily
            sd_log = float(np.std(log_ex, ddof=1))
            sharpe_log_ex = float(np.mean(log_ex) / sd_log * math.sqrt(365.0)) if sd_log > 1e-12 else 0.0
        else:
            sharpe_ex = 0.0
            sharpe_log_ex = 0.0

        if eff_days >= 1:
            eff_final = float(eff_df["mtm_equity"].iloc[-1])
            eff_roi_dec = (eff_final / max(start_eq_eff, 1e-12)) - 1.0
            if (1.0 + eff_roi_dec) > 1e-12:
                log_cagr = math.log(1.0 + eff_roi_dec) * (365.0 / float(eff_days))
                cagr_pct = float(math.expm1(min(20.0, max(-20.0, log_cagr))) * 100.0)
            else:
                cagr_pct = -100.0
            excess_cagr_pct = cagr_pct - rf_ann
        else:
            cagr_pct = 0.0
            excess_cagr_pct = 0.0

        if "active_positions_count" in eff_df.columns and "gross_exposure_pct" in eff_df.columns:
            act_mask = (pd.to_numeric(eff_df["active_positions_count"], errors="coerce").fillna(0.0) > 0.0) | (
                pd.to_numeric(eff_df["gross_exposure_pct"], errors="coerce").fillna(0.0) > 1e-9
            )
            active_days = int(act_mask.sum())
            exposure_pct = (100.0 * active_days / float(eff_days)) if eff_days > 0 else 0.0
        else:
            active_days = int(hl.get("active_days") or 0)
            exposure_pct = float(hl.get("exposure_pct") or 0.0)

        peak_mdd = float(hl.get("peak_intraday_mdd_pct", hl.get("realized_mdd_pct", 0.0)))
        abs_mdd = abs(peak_mdd)
        if active_days == 0 or eff_days == 0:
            calmar_ex = 0.0
        elif abs_mdd > 1e-6:
            calmar_ex = excess_cagr_pct / abs_mdd
        else:
            calmar_ex = 99.0 if excess_cagr_pct > 0.0 else (-99.0 if excess_cagr_pct < 0.0 else 0.0)

        closed_rt = (
            int(hl["closed_roundtrips"])
            if hl.get("closed_roundtrips") is not None
            else sum(1 for t in sim_trades if str(t.get("exit_reason") or "") != "end_of_window")
        )

        # Flag arithmetic-geometric divergence on legacy v0.6.0 artifacts too
        roi_v = float(hl.get("roi_pct", 0.0))
        if (roi_v < 0.0 and (sharpe_ann > 0.0 or sharpe_ex > 0.0)) or (sharpe_ex > 0.10 and sharpe_log_ex < -0.05):
            if "ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE" not in warnings:
                warnings.append("ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE")

        hl.update(
            {
                "cagr_pct": round(cagr_pct, 4),
                "excess_cagr_pct": round(excess_cagr_pct, 4),
                "rf_annual_pct": round(rf_ann, 4),
                "sharpe_ann": round(sharpe_ann, 4),
                "sharpe_excess_ann": round(sharpe_ex, 4),
                "sharpe_log_excess_ann": round(sharpe_log_ex, 4),
                "calmar_excess": round(calmar_ex, 4),
                "ann_vol_pct": round(ann_vol_pct, 4),
                "active_days": int(active_days),
                "exposure_pct": round(exposure_pct, 2),
                "closed_roundtrips": int(closed_rt),
            }
        )
        # Filter quarterly stability strictly >= 45 effective days for statistical cleanliness
        valid_q = [q for q in quarterly if int(q.get("days", 0)) >= 45]
        if not valid_q and eff_days >= 45:
            valid_q = compute_quarterly_stability(work, min_quarter_days=45)
        quarterly = valid_q

    return {
        "dir": str(rep_dir),
        "eval_tag": rep_doc.get("eval_tag"),
        "kernel": rep_doc.get("kernel"),
        "mode": rep_doc.get("mode"),
        "exec_tf": rep_doc.get("exec_tf"),
        "timing": rep_doc.get("timing"),
        "spec_sha256": rep_doc.get("spec_sha256"),
        "lockbox_freeze_sha256": rep_doc.get("lockbox_freeze_sha256"),
        "warmup": rep_doc.get("warmup") or {},
        "window": win,
        "headline": hl,
        "claimed_vs_replicated": rep_doc.get("claimed_vs_replicated"),
        "quarterly_stability": quarterly,
        "dsr": dsr,
        "warnings": warnings,
        "ablations": rep_doc.get("ablations") or {},
        "daily_df": daily_df,
        "sim_trades": sim_trades,
    }


def _pack_daily_series(df: pd.DataFrame | None) -> dict[str, Any] | None:
    if df is None or df.empty or "date_utc" not in df.columns or "mtm_equity" not in df.columns:
        return None
    eq = pd.to_numeric(df["mtm_equity"], errors="coerce").ffill().fillna(10_000.0).to_numpy(dtype=float)
    ret = (
        pd.to_numeric(df["daily_mtm_ret"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if "daily_mtm_ret" in df.columns
        else np.zeros(len(eq), dtype=float)
    )
    roll_max = np.maximum.accumulate(np.maximum(eq, 1e-9))
    dd = np.where(roll_max > 1e-12, (eq - roll_max) / roll_max * 100.0, 0.0)
    act = (
        pd.to_numeric(df["active_positions_count"], errors="coerce").fillna(0).astype(int).tolist()
        if "active_positions_count" in df.columns
        else [0] * len(eq)
    )
    exp = (
        [round(float(x), 1) for x in pd.to_numeric(df["gross_exposure_pct"], errors="coerce").fillna(0.0)]
        if "gross_exposure_pct" in df.columns
        else [0.0] * len(eq)
    )
    cash = (
        [1 if bool(x) else 0 for x in df["cash_regime_on"]]
        if "cash_regime_on" in df.columns
        else [1 if a == 0 else 0 for a in act]
    )
    warm = (
        [1 if bool(x) else 0 for x in df["is_warmup"]]
        if "is_warmup" in df.columns
        else [0] * len(eq)
    )
    btc_col = None
    has_btc = False
    if "btc_benchmark_daily_ret" in df.columns:
        b_arr = pd.to_numeric(df["btc_benchmark_daily_ret"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(b_arr).any():
            has_btc = True
            btc_col = [round(float(x), 6) if np.isfinite(x) else None for x in b_arr]

    return {
        "dates": df["date_utc"].astype(str).tolist(),
        "eq": [round(float(x), 2) for x in eq],
        "ret": [round(float(x) * 100.0, 4) for x in ret],
        "dd": [round(float(x), 3) for x in dd],
        "act": act,
        "exp": exp,
        "cash": cash,
        "warm": warm,
        "btc_ret": btc_col,
        "has_btc": has_btc,
    }


def _pack_columnar_trades(
    dev_trades: list[dict[str, Any]],
    virgin_trades: list[dict[str, Any]],
) -> dict[str, Any]:
    """Columnar dictionary-compressed trade tape supporting 4,000+ trades with zero truncation."""
    syms: list[str] = []
    sym_idx: dict[str, int] = {}
    reasons: list[str] = []
    reason_idx: dict[str, int] = {}
    rows: list[list[Any]] = []

    def _add(trades: list[dict[str, Any]], split_id: int) -> None:
        for t in trades:
            s = str(t.get("symbol") or t.get("canonical_symbol") or "")
            if s not in sym_idx:
                sym_idx[s] = len(syms)
                syms.append(s)
            rsn = str(t.get("exit_reason") or t.get("entry_mode") or "")
            if rsn not in reason_idx:
                reason_idx[rsn] = len(reasons)
                reasons.append(rsn)
            d_raw = str(t.get("direction") or "LONG").upper()
            d_sign = 1 if d_raw == "LONG" else -1
            o_ms = int(t.get("open_ts_ms") or 0)
            c_ms = int(t.get("close_ts_ms") or 0)
            ep = float(t.get("entry_px") or t.get("avg_entry_price") or 0.0)
            xp = float(t.get("exit_px") or t.get("avg_exit_price") or 0.0)
            ntl = float(t.get("notional_usd") or t.get("peak_notional_usd") or 0.0)
            gross = float(t.get("gross_pnl_usd") or t.get("gross_pnl_quote") or 0.0)
            fee = float(t.get("fee_usd") or t.get("total_fees_quote") or 0.0)
            fund = float(t.get("funding_usd") or t.get("total_funding_quote") or 0.0)
            net = float(t.get("net_pnl_usd") or t.get("net_pnl_quote") or 0.0)
            mae = float(t.get("mae_pct") or 0.0)
            rows.append(
                [
                    len(rows) + 1,
                    sym_idx[s],
                    d_sign,
                    o_ms // 1000,
                    c_ms // 1000,
                    round(ep, 6),
                    round(xp, 6),
                    round(ntl, 2),
                    round(gross, 2),
                    round(fee, 2),
                    round(fund, 2),
                    round(net, 2),
                    round(mae, 2),
                    reason_idx[rsn],
                    split_id,
                ]
            )

    _add(dev_trades, 0)
    _add(virgin_trades, 1)
    return {
        "syms": syms,
        "reasons": reasons,
        "splits": ["DEV", "VIRGIN"],
        "total": len(rows),
        "rows": rows,
    }


def _load_ledger_fallback_from_disk(
    root: Path,
    forensics_doc: dict[str, Any] | None,
    rf_annual_pct: float = 4.0,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[dict[str, Any]]]:
    """Hydrate Ledger Mode headline metrics, equity curve & trade tape from `forensics.json` + `ledger.sqlite`."""
    if not isinstance(forensics_doc, dict) or not forensics_doc.get("forensics"):
        return None, None, []

    hl_f = (forensics_doc.get("forensics") or {}).get("headline") or {}
    db_path = root / "ledger.sqlite"
    trades: list[dict[str, Any]] = []
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                """
                SELECT canonical_symbol, direction, open_ts_ms, close_ts_ms,
                       avg_entry_price, avg_exit_price, peak_notional_usd,
                       gross_pnl_quote, total_fees_quote, total_funding_quote,
                       net_pnl_quote, mae_pct, entry_mode, equity_at_open
                FROM round_trips
                ORDER BY open_ts_ms ASC, COALESCE(close_ts_ms, open_ts_ms) ASC
                """
            )
            for row in cur.fetchall():
                trades.append(dict(row))
            conn.close()
        except Exception:
            trades = []

    # Build realized daily equity curve from round_trips when available
    series_packed: dict[str, Any] | None = None
    cagr_pct: float | None = None
    excess_cagr_pct: float | None = None
    sharpe_ann = hl_f.get("daily_sharpe_ann")
    sharpe_ex = hl_f.get("daily_sharpe_ann")
    sharpe_log_ex: float | None = None
    ann_vol_pct: float | None = None
    calmar_ex: float | None = None
    roi_pct: float | None = None
    peak_mdd = float(hl_f.get("max_drawdown_pct") or 0.0)

    closed_with_ts = [t for t in trades if t.get("close_ts_ms")]
    if closed_with_ts:
        init_eq_cands = [float(t["equity_at_open"]) for t in closed_with_ts if t.get("equity_at_open") and float(t["equity_at_open"]) > 0]
        base_eq = init_eq_cands[0] if init_eq_cands else max(10_000.0, abs(float(hl_f.get("net_pnl_usd") or 0.0)) * 2.0)
        by_day: dict[str, float] = {}
        day_cnt: dict[str, int] = {}
        for t in closed_with_ts:
            d_str = datetime.fromtimestamp(int(t["close_ts_ms"]) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            by_day[d_str] = by_day.get(d_str, 0.0) + float(t.get("net_pnl_quote") or 0.0)
            day_cnt[d_str] = day_cnt.get(d_str, 0) + 1
        dates = sorted(by_day.keys())
        eqs: list[float] = []
        rets: list[float] = []
        dds: list[float] = []
        eq_cur = base_eq
        peak = base_eq
        for d in dates:
            prev = eq_cur
            eq_cur = eq_cur + by_day[d]
            r = (eq_cur / max(prev, 1e-9)) - 1.0 if prev > 1e-9 else 0.0
            if eq_cur > peak:
                peak = eq_cur
            dd = ((eq_cur - peak) / max(peak, 1e-9)) * 100.0 if peak > 1e-9 else 0.0
            eqs.append(round(eq_cur, 2))
            rets.append(round(r * 100.0, 4))
            dds.append(round(dd, 3))
        if dates:
            series_packed = {
                "dates": dates,
                "eq": eqs,
                "ret": rets,
                "dd": dds,
                "act": [day_cnt[d] for d in dates],
                "exp": [100.0] * len(dates),
                "cash": [0] * len(dates),
                "warm": [0] * len(dates),
                "btc_ret": None,
                "has_btc": False,
            }
            roi_dec = (eqs[-1] / max(base_eq, 1e-9)) - 1.0
            roi_pct = round(roi_dec * 100.0, 2)
            cal_days = max(1, int(hl_f.get("calendar_days") or len(dates)))
            rf_ann = float(rf_annual_pct)
            if (1.0 + roi_dec) > 1e-12:
                log_cagr = math.log(1.0 + roi_dec) * (365.0 / float(cal_days))
                cagr_pct = round(float(math.expm1(min(20.0, max(-20.0, log_cagr))) * 100.0), 2)
            else:
                cagr_pct = -100.0
            excess_cagr_pct = round(cagr_pct - rf_ann, 2)
            r_arr = np.asarray([x / 100.0 for x in rets], dtype=float)
            if len(r_arr) >= 2:
                rf_daily = ((1.0 + rf_ann / 100.0) ** (1.0 / 365.0) - 1.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0
                log_rf_d = (math.log(max(1.0 + rf_ann / 100.0, 1e-9)) / 365.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0
                sd = float(np.std(r_arr, ddof=1))
                ann_vol_pct = round(sd * math.sqrt(365.0) * 100.0, 2)
                if sd > 1e-12:
                    sharpe_ann = round(float(np.mean(r_arr) / sd * math.sqrt(365.0)), 3)
                    ex_r = r_arr - rf_daily
                    sharpe_ex = round(float(np.mean(ex_r) / max(float(np.std(ex_r, ddof=1)), 1e-12) * math.sqrt(365.0)), 3)
                    log_ex = np.log(np.maximum(1.0 + r_arr, 1e-9)) - log_rf_d
                    sd_l = float(np.std(log_ex, ddof=1))
                    sharpe_log_ex = round(float(np.mean(log_ex) / sd_l * math.sqrt(365.0)), 3) if sd_l > 1e-12 else 0.0
            peak_mdd = min(peak_mdd, min(dds) if dds else 0.0)
            abs_mdd = abs(peak_mdd)
            if abs_mdd > 1e-6 and excess_cagr_pct is not None:
                calmar_ex = round(excess_cagr_pct / abs_mdd, 2)

    dev_fallback = {
        "dir": str(root),
        "eval_tag": "LEDGER_OBSERVED",
        "kernel": ((forensics_doc.get("botness") or {}).get("primary_archetype") or "ledger"),
        "mode": "observed",
        "exec_tf": "auto",
        "timing": "observed_fills",
        "spec_sha256": None,
        "lockbox_freeze_sha256": None,
        "warmup": {},
        "window": {
            "calendar_days": int(hl_f.get("calendar_days") or 0),
            "effective_eval_days": int(hl_f.get("calendar_days") or 0),
        },
        "headline": {
            "roi_pct": roi_pct,
            "cagr_pct": cagr_pct,
            "excess_cagr_pct": excess_cagr_pct,
            "rf_annual_pct": round(float(rf_annual_pct), 4),
            "sharpe_ann": sharpe_ann,
            "sharpe_excess_ann": sharpe_ex,
            "sharpe_log_excess_ann": sharpe_log_ex,
            "calmar_excess": calmar_ex,
            "ann_vol_pct": ann_vol_pct,
            "peak_intraday_mdd_pct": round(peak_mdd, 3),
            "realized_mdd_pct": round(float(hl_f.get("max_drawdown_pct") or 0.0), 3),
            "win_rate": float(hl_f.get("win_rate") or 0.0),
            "payoff_ratio": float(hl_f.get("payoff_ratio") or hl_f.get("profit_factor") or 0.0),
            "trades_count": int(hl_f.get("closed_positions") or len(trades)),
            "closed_roundtrips": int(hl_f.get("closed_positions") or len(trades)),
            "active_days": int(hl_f.get("active_trading_days") or 0),
            "exposure_pct": round(
                100.0 * float(hl_f.get("active_trading_days") or 0) / max(1.0, float(hl_f.get("calendar_days") or 1)),
                1,
            ),
            "htar": 1.0,
            "gross_price_pnl_pct": None,
            "fee_drag_pct": None,
            "funding_pnl_pct": None,
        },
        "claimed_vs_replicated": None,
        "quarterly_stability": [],
        "dsr": forensics_doc.get("dsr") or {},
        "warnings": [],
        "ablations": {},
    }
    return dev_fallback, series_packed, trades


def _classify_strategy_status(
    feas_light: str,
    barrier_codes: list[str],
    dev_block: dict[str, Any] | None,
    virgin_block: dict[str, Any] | None,
    lockbox_res: dict[str, Any] | None,
    lockbox_freeze: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute honest display verdict, audit notes, and status bucket for single-page & leaderboard."""
    only_tool_gap = bool(barrier_codes) and all(c in TOOL_PRIMITIVE_GAP_CODES for c in barrier_codes)
    audit_notes: list[str] = []

    if dev_block is None and virgin_block is None:
        if feas_light == "BLACK":
            return {
                "bucket": "GATED_BLACK",
                "verdict": "REJECTED_BLACK",
                "recorded_verdict": None,
                "label_zh": "太主观已拒跑",
                "label_en": "REJECTED · BLACK",
                "tone": "black",
                "is_gated": True,
                "only_tool_gap": False,
                "audit_notes": audit_notes,
            }
        if feas_light == "RED":
            return {
                "bucket": "GATED_RED",
                "verdict": "TOOL_GAP" if only_tool_gap else "GATED_RED",
                "recorded_verdict": None,
                "label_zh": "策略机制暂不支持" if only_tool_gap else "缺数据已停手",
                "label_en": "TOOL GAP" if only_tool_gap else "GATED · RED",
                "tone": "yellow" if only_tool_gap else "red",
                "is_gated": True,
                "only_tool_gap": only_tool_gap,
                "audit_notes": (
                    ["当前回测引擎暂未内置该专属指标，但策略本身并非机构黑盒，可另行写脚本复现。"] if only_tool_gap else []
                ),
            }
        if feas_light == "YELLOW":
            return {
                "bucket": "GATED_YELLOW",
                "verdict": "GATED_YELLOW",
                "recorded_verdict": None,
                "label_zh": "待补行情/确认",
                "label_en": "PENDING · YELLOW",
                "tone": "yellow",
                "is_gated": True,
                "only_tool_gap": only_tool_gap,
                "audit_notes": audit_notes,
            }
        return {
            "bucket": "DEV_ONLY",
            "verdict": "SPEC_ONLY",
            "recorded_verdict": None,
            "label_zh": "仅规格书",
            "label_en": "SPEC ONLY",
            "tone": "muted",
            "is_gated": False,
            "only_tool_gap": False,
            "audit_notes": audit_notes,
        }

    # Replicated strategy (has DEV and/or Virgin)
    if lockbox_res is not None:
        rec_v = str(lockbox_res.get("verdict") or "").strip().upper()
        checks = lockbox_res.get("checks") or {}
        is_v07_result = "sample_pass" in checks or rec_v in ("INCONCLUSIVE", "INCONCLUSIVE_BASIS_PROXY")
        eff_v = rec_v

        if not is_v07_result and virgin_block is not None:
            vhl = virgin_block["headline"]
            vwarns = set(virgin_block.get("warnings") or [])
            v_rt = int(vhl.get("closed_roundtrips") or 0)
            v_tot = int(vhl.get("trades_count") or 0)
            v_exp = float(vhl.get("exposure_pct") or 0.0)
            v_roi = float(vhl.get("roi_pct") or 0.0)
            v_exc = float(vhl.get("excess_cagr_pct") or 0.0)
            v_sre = float(vhl.get("sharpe_excess_ann") or 0.0)
            v_mdd = float(vhl.get("peak_intraday_mdd_pct") or 0.0)
            v_kernel = str(virgin_block.get("kernel") or "").lower()
            crit_mdd = float((lockbox_res.get("criteria") or {}).get("max_intraday_mdd_pct", -12.0))

            if v_kernel == "funding_carry" and "SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED" in vwarns:
                if rec_v == "PASS":
                    eff_v = "INCONCLUSIVE_BASIS_PROXY" if v_exc > 0 else "FAIL"
                    audit_notes.append(
                        f"缺独立现货基差数据：留出盲测期扣除 4% 无风险年息后超额年化为 {v_exc:+.2f}%，且暂未计入现货插针基差波动，裁决上限调整为「{'缺现货基差待证' if v_exc > 0 else '盲测淘汰'}」。"
                    )
            elif v_tot == 0 or (v_rt < 3 and v_mdd >= crit_mdd and v_roi > -5.0) or (v_exp < 5.0 and v_roi > -5.0):
                eff_v = "INCONCLUSIVE"
                if v_tot == 0:
                    audit_notes.append(
                        f"空仓避险说明：留出盲测期全程空仓避险（0 笔成交、持仓占比 {v_exp:.1f}%），缺乏实盘检验样本，因此裁决为「样本不足待证」（既不误杀也不直接放行）。"
                    )
                else:
                    audit_notes.append(
                        f"样本偏少说明：留出盲测期仅成交 {v_tot} 笔（持仓占比 {v_exp:.1f}%），尚不足以确认不是运气，因此裁决为「样本不足待证」。"
                    )
            elif rec_v == "PASS" and (v_exc <= 0.0 or v_sre < 0.5):
                audit_notes.append(
                    f"基准提示：扣除 4% 无风险年息后，留出盲测期超额年化为 {v_exc:+.2f}%、超额夏普 {v_sre:.2f}，实际优势偏弱。"
                )
        elif lockbox_res.get("verdict_reasons"):
            audit_notes.extend(str(r) for r in lockbox_res["verdict_reasons"])

        if eff_v == "PASS":
            return {
                "bucket": "PASS",
                "verdict": "PASS",
                "recorded_verdict": rec_v,
                "label_zh": "盲测通过",
                "label_en": "VIRGIN PASS",
                "tone": "pos",
                "is_gated": False,
                "only_tool_gap": False,
                "audit_notes": audit_notes,
            }
        if eff_v == "INCONCLUSIVE_BASIS_PROXY":
            return {
                "bucket": "INCONCLUSIVE",
                "verdict": "INCONCLUSIVE_BASIS_PROXY",
                "recorded_verdict": rec_v,
                "label_zh": "缺现货基差待证",
                "label_en": "INCONCLUSIVE · BASIS PROXY",
                "tone": "warn",
                "is_gated": False,
                "only_tool_gap": False,
                "audit_notes": audit_notes,
            }
        if eff_v == "INCONCLUSIVE":
            return {
                "bucket": "INCONCLUSIVE",
                "verdict": "INCONCLUSIVE",
                "recorded_verdict": rec_v,
                "label_zh": "样本不足待证",
                "label_en": "INCONCLUSIVE",
                "tone": "warn",
                "is_gated": False,
                "only_tool_gap": False,
                "audit_notes": audit_notes,
            }
        return {
            "bucket": "FAIL",
            "verdict": "FAIL",
            "recorded_verdict": rec_v,
            "label_zh": "盲测淘汰",
            "label_en": "VIRGIN FAIL",
            "tone": "neg",
            "is_gated": False,
            "only_tool_gap": False,
            "audit_notes": audit_notes,
        }

    if virgin_block is not None:
        return {
            "bucket": "DEV_ONLY",
            "verdict": "VIRGIN_UNSCORED",
            "recorded_verdict": None,
            "label_zh": "待盲测裁决",
            "label_en": "VIRGIN UNEVALUATED",
            "tone": "muted",
            "is_gated": False,
            "only_tool_gap": False,
            "audit_notes": audit_notes,
        }

    d_hl = (dev_block or {}).get("headline") or {}
    d_roi = float(d_hl.get("roi_pct") or 0.0)
    d_exc = float(d_hl.get("excess_cagr_pct") if d_hl.get("excess_cagr_pct") is not None else d_roi)
    dev_failed = d_roi <= 0.0 or d_exc <= 0.0
    return {
        "bucket": "DEV_ONLY",
        "verdict": "DEV_ONLY",
        "recorded_verdict": None,
        "label_zh": "历史未过关" if dev_failed else "仅跑历史回测",
        "label_en": "DEV FAILED" if dev_failed else "DEV ONLY",
        "tone": "neg" if dev_failed else "muted",
        "is_gated": False,
        "only_tool_gap": False,
        "audit_notes": audit_notes,
    }


def load_strategy_view(
    pkg_dir: str | Path,
    rf_annual_pct: float = 4.0,
) -> dict[str, Any]:
    """Load complete normalized single-strategy view directly from disk (Ledger Mode, Text Mode, or Gated)."""
    root = Path(pkg_dir)
    spec = _safe_read_json(root / "strategy_spec.json") or {}
    forensics_doc = _safe_read_json(root / "forensics.json")
    lockbox_freeze = _safe_read_json(root / "lockbox_freeze.json")
    lockbox_res = _safe_read_json(root / "lockbox_result.json")

    source_mode = str(spec.get("source_mode") or ("ledger" if forensics_doc else "text_spec")).strip().lower()
    src_meta = dict(spec.get("source_meta") or {})
    slug = root.name
    name = str(spec.get("name") or (forensics_doc or {}).get("fingerprint", {}).get("name") or slug).strip()
    title = str(src_meta.get("title") or name).strip()

    feas = (
        spec.get("feasibility")
        or (forensics_doc or {}).get("feasibility")
        or {"tier": "LOW_RETAIL_VIABLE", "traffic_light": "GREEN", "barrier_codes": [], "rationale": ""}
    )
    feas_light = str(feas.get("traffic_light") or "GREEN").strip().upper()
    feas_tier = str(feas.get("tier") or "LOW_RETAIL_VIABLE").strip()
    barrier_codes = [str(c).strip() for c in (feas.get("barrier_codes") or []) if str(c).strip()]
    barriers_detail = [
        {
            "code": c,
            "title_zh": BARRIER_CATALOG.get(c, (c, ""))[0],
            "desc_en": BARRIER_CATALOG.get(c, ("", "Explicit strategy feasibility barrier."))[1],
            "is_tool_gap": c in TOOL_PRIMITIVE_GAP_CODES,
        }
        for c in barrier_codes
    ]

    dev_dir = _find_rep_dir(root, ("rep_dev", "rep", "replication"))
    virgin_dir = _find_rep_dir(root, ("rep_virgin", "virgin_rep"))
    dev_block = _enrich_replication_block(dev_dir, rf_annual_pct=rf_annual_pct)
    virgin_block = _enrich_replication_block(virgin_dir, rf_annual_pct=rf_annual_pct)

    ledger_fallback_series: dict[str, Any] | None = None
    ledger_fallback_trades: list[dict[str, Any]] = []
    is_ledger_observed_only = False
    if dev_block is None and virgin_block is None and isinstance(forensics_doc, dict) and forensics_doc.get("forensics"):
        dev_fb, ser_fb, tr_fb = _load_ledger_fallback_from_disk(root, forensics_doc, rf_annual_pct=rf_annual_pct)
        if dev_fb is not None:
            dev_block = dev_fb
            ledger_fallback_series = ser_fb
            ledger_fallback_trades = tr_fb
            is_ledger_observed_only = True

    kernel = (
        (dev_block or {}).get("kernel")
        or (virgin_block or {}).get("kernel")
        or spec.get("kernel")
        or (next(iter((spec.get("kernel_params") or {}).keys()), None) if isinstance(spec.get("kernel_params"), dict) else None)
    )
    archetype = str(
        spec.get("archetype")
        or ((forensics_doc or {}).get("botness") or {}).get("primary_archetype")
        or "unknown"
    )
    timeframe = str(
        (dev_block or {}).get("exec_tf")
        or spec.get("timeframe")
        or "auto"
    )
    mode = str((dev_block or {}).get("mode") or (lockbox_freeze or {}).get("mode") or "auto")

    status = _classify_strategy_status(
        feas_light=feas_light,
        barrier_codes=barrier_codes,
        dev_block=dev_block,
        virgin_block=virgin_block,
        lockbox_res=lockbox_res,
        lockbox_freeze=lockbox_freeze,
    )
    if is_ledger_observed_only and lockbox_res is None:
        status = {
            **status,
            "verdict": "LEDGER_DISSECTED",
            "label_zh": "实盘取证 · LEDGER",
            "label_en": "LEDGER FORENSICS",
            "tone": "black" if feas_light == "BLACK" else ("red" if feas_light == "RED" else "accent"),
            "is_gated": False,
        }

    virgin_start_ts_ms = (lockbox_freeze or {}).get("virgin_start_ts_ms")
    virgin_start_date: str | None = None
    if virgin_start_ts_ms:
        virgin_start_date = datetime.fromtimestamp(int(virgin_start_ts_ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    elif virgin_block and virgin_block.get("daily_df") is not None and not virgin_block["daily_df"].empty:
        virgin_start_date = str(virgin_block["daily_df"]["date_utc"].iloc[0])

    dev_series = (
        ledger_fallback_series
        if is_ledger_observed_only
        else (_pack_daily_series(dev_block["daily_df"]) if dev_block else None)
    )
    vir_series = _pack_daily_series(virgin_block["daily_df"]) if virgin_block else None
    has_btc = bool((dev_series and dev_series.get("has_btc")) or (vir_series and vir_series.get("has_btc")))

    dev_trades = ledger_fallback_trades if is_ledger_observed_only else (dev_block["sim_trades"] if dev_block else [])
    vir_trades = virgin_block["sim_trades"] if virgin_block else []
    trades_packed = _pack_columnar_trades(dev_trades, vir_trades)

    prov = dict(spec.get("rule_provenance") or {})
    explicit_rules = [str(r) for r in (prov.get("explicit_rules") or [])]
    inferred_params = dict(prov.get("inferred_params~") or prov.get("inferred_params") or {})
    unresolved_gaps = [str(g) for g in (prov.get("unresolved_gaps") or (forensics_doc or {}).get("unresolved") or [])]
    claimed_perf = dict(spec.get("claimed_performance") or {})

    # Aggregate unique warnings across DEV & Virgin
    all_warnings = list(
        dict.fromkeys(
            [
                *((dev_block or {}).get("warnings") or []),
                *((virgin_block or {}).get("warnings") or []),
            ]
        )
    )

    freeze_sha = (
        (lockbox_res or {}).get("freeze_sha256_verified")
        or (virgin_block or {}).get("lockbox_freeze_sha256")
        or None
    )
    if freeze_sha is None and (root / "lockbox_freeze.sha256").exists():
        try:
            freeze_sha = (root / "lockbox_freeze.sha256").read_text(encoding="utf-8").strip().split()[0]
        except Exception:
            freeze_sha = None

    has_parent_leaderboard = (root.parent / "leaderboard.html").exists()

    # Strip heavy raw DataFrames from JSON-serializable view payload
    def _strip_block(b: dict[str, Any] | None) -> dict[str, Any] | None:
        if b is None:
            return None
        return {k: v for k, v in b.items() if k not in ("daily_df", "sim_trades")}

    # Timeline metadata (exact dates & day counts for visual timeline strip & charts)
    def _short_ym(d_str: str | None) -> str:
        if not d_str or len(d_str) < 7:
            return ""
        return f"{d_str[2:4]}.{d_str[5:7]}"

    dev_dates = (dev_series or {}).get("dates") or []
    vir_dates = (vir_series or {}).get("dates") or []
    dev_start = dev_dates[0] if dev_dates else None
    dev_end = dev_dates[-1] if dev_dates else None
    dev_days = int((dev_block or {}).get("window", {}).get("calendar_days") or len(dev_dates))
    warmup_days = int(sum((dev_series or {}).get("warm") or []))
    vir_start = vir_dates[0] if vir_dates else virgin_start_date
    vir_end = vir_dates[-1] if vir_dates else None
    vir_days = int((virgin_block or {}).get("window", {}).get("calendar_days") or len(vir_dates))
    dev_short = f"{_short_ym(dev_start)}–{_short_ym(dev_end)}" if (dev_start and dev_end) else ""
    vir_short = f"{_short_ym(vir_start)}–{_short_ym(vir_end)}" if (vir_start and vir_end) else ""
    timeline_meta = {
        "dev_start": dev_start,
        "dev_end": dev_end,
        "dev_days": dev_days,
        "dev_short": dev_short,
        "warmup_days": warmup_days,
        "split_date": vir_start,
        "vir_start": vir_start,
        "vir_end": vir_end,
        "vir_days": vir_days,
        "vir_short": vir_short,
    }

    # Compact two-zone sparkline preview (independently sampled so DEV/Virgin split is crystal-clear!)
    def _sample_pts(seq: list[float], max_pts: int) -> list[float]:
        if len(seq) <= max_pts:
            return list(seq)
        idxs = [round(i * (len(seq) - 1) / (max_pts - 1)) for i in range(max_pts)]
        return [seq[i] for i in idxs]

    spark_eq: list[float] = []
    spark_split_idx = -1
    if dev_series and dev_series["eq"]:
        dev_s = _sample_pts(list(dev_series["eq"]), 46)
        spark_eq.extend(dev_s)
        if vir_series and vir_series["eq"]:
            spark_split_idx = len(spark_eq) - 1
            v0 = vir_series["eq"][0] or 10_000.0
            scale = spark_eq[-1] / max(v0, 1e-9)
            vir_scaled = [round(x * scale, 2) for x in vir_series["eq"]]
            vir_s = _sample_pts(vir_scaled, 22)
            # Drop duplicated anchor point if identical so split_idx points cleanly at junction
            spark_eq.extend(vir_s[1:] if len(vir_s) > 1 else vir_s)
    elif vir_series and vir_series["eq"]:
        spark_eq = _sample_pts(list(vir_series["eq"]), 48)

    spark_chart = {
        "vals": spark_eq,
        "split_idx": spark_split_idx,
        "start_date": dev_start or vir_start,
        "split_date": vir_start if spark_split_idx >= 0 else None,
        "end_date": vir_end or dev_end,
        "dev_days": dev_days,
        "vir_days": vir_days,
        "dev_roi": ((dev_block or {}).get("headline") or {}).get("roi_pct"),
        "vir_roi": ((virgin_block or {}).get("headline") or {}).get("roi_pct"),
    }

    return {
        "schema": "rea-quant-view/1",
        "pkg_dir": str(root),
        "slug": slug,
        "name": name,
        "title": title,
        "source_mode": source_mode,
        "source_meta": src_meta,
        "archetype": archetype,
        "kernel": kernel,
        "timeframe": timeframe,
        "mode": mode,
        "rf_annual_pct": round(float(rf_annual_pct), 4),
        "has_parent_leaderboard": has_parent_leaderboard,
        "timeline": timeline_meta,
        "feasibility": {
            "traffic_light": feas_light,
            "tier": feas_tier,
            "barrier_codes": barrier_codes,
            "barriers": barriers_detail,
            "rationale": str(feas.get("rationale") or "").strip(),
        },
        "status": status,
        "lockbox": {
            "frozen": lockbox_freeze is not None,
            "evaluated": lockbox_res is not None,
            "freeze_sha256": freeze_sha,
            "virgin_start_ts_ms": virgin_start_ts_ms,
            "virgin_start_date": virgin_start_date,
            "frequency_tier": (lockbox_freeze or {}).get("frequency_tier"),
            "split_policy": (lockbox_freeze or {}).get("split_policy"),
            "pass_criteria": (lockbox_freeze or {}).get("pass_criteria") or (lockbox_res or {}).get("criteria") or {},
            "result": lockbox_res,
        },
        "dev": _strip_block(dev_block),
        "virgin": _strip_block(virgin_block),
        "series": {
            "dev": dev_series,
            "virgin": vir_series,
            "virgin_start_date": virgin_start_date,
            "has_btc": has_btc,
            "spark": spark_eq,
            "spark_chart": spark_chart,
        },
        "trades": trades_packed,
        "claimed_performance": claimed_perf,
        "rule_provenance": {
            "explicit_rules": explicit_rules,
            "inferred_params": inferred_params,
            "unresolved_gaps": unresolved_gaps,
        },
        "dual_spec": {
            "faithful_spec": spec.get("faithful_spec") or {},
            "hardened_spec": spec.get("hardened_spec") or {},
            "kernel_params": (spec.get("kernel_params") or {}).get(kernel, {}) if kernel else (spec.get("kernel_params") or {}),
        },
        "warnings": all_warnings,
        "forensics": forensics_doc,
    }


def load_batch_audit_view(
    audit_root: str | Path,
    rf_annual_pct: float = 4.0,
) -> dict[str, Any]:
    """Load all strategy subdirs under `audit_root` + batch DSR & conversion funnel for `leaderboard.html`."""
    root = Path(audit_root)
    views: list[dict[str, Any]] = []
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if not ((sub / "strategy_spec.json").exists() or (sub / "forensics.json").exists() or (sub / "STRATEGY.md").exists()):
            continue
        views.append(load_strategy_view(sub, rf_annual_pct=rf_annual_pct))

    # Load or compute batch DSR (dev split)
    batch_dsr_path = root / "batch_dsr.json"
    batch_dsr = _safe_read_json(batch_dsr_path)
    if not isinstance(batch_dsr, dict) or abs(float(batch_dsr.get("rf_annual_pct", -999.0)) - float(rf_annual_pct)) > 1e-6:
        batch_dsr = compute_batch_dsr(root, split="dev", rf_annual_pct=rf_annual_pct, write_json=False)

    dsr_by_slug = {str(item["slug"]): item for item in (batch_dsr.get("strategies") or []) if isinstance(item, dict) and item.get("slug")}

    # Funnel counters
    total = len(views)
    gated_red = sum(1 for v in views if v["status"]["bucket"] == "GATED_RED")
    gated_black = sum(1 for v in views if v["status"]["bucket"] == "GATED_BLACK")
    gated_yellow = sum(1 for v in views if v["status"]["bucket"] == "GATED_YELLOW")
    replicated_dev = sum(1 for v in views if v["dev"] is not None)
    frozen_cnt = sum(1 for v in views if v["lockbox"]["frozen"])
    virgin_pass = sum(1 for v in views if v["status"]["bucket"] == "PASS")
    virgin_inconc = sum(1 for v in views if v["status"]["bucket"] == "INCONCLUSIVE")
    virgin_fail = sum(1 for v in views if v["status"]["bucket"] == "FAIL")

    rows: list[dict[str, Any]] = []
    for v in views:
        dhl = (v["dev"] or {}).get("headline") or {}
        vhl = (v["virgin"] or {}).get("headline") or {}
        b_item = dsr_by_slug.get(v["slug"]) or {}
        rows.append(
            {
                "slug": v["slug"],
                "name": v["name"],
                "title": v["title"],
                "source_mode": v["source_mode"],
                "source_type": (v["source_meta"] or {}).get("source_type") or v["source_mode"],
                "author": (v["source_meta"] or {}).get("author_or_channel") or "",
                "light": v["feasibility"]["traffic_light"],
                "tier": v["feasibility"]["tier"],
                "barrier_codes": v["feasibility"]["barrier_codes"],
                "rationale": v["feasibility"]["rationale"],
                "archetype": v["archetype"],
                "kernel": v["kernel"] or "GATED",
                "timeframe": v["timeframe"],
                "bucket": v["status"]["bucket"],
                "verdict": v["status"]["verdict"],
                "recorded_verdict": v["status"]["recorded_verdict"],
                "label_zh": v["status"]["label_zh"],
                "label_en": v["status"]["label_en"],
                "tone": v["status"]["tone"],
                "is_gated": v["status"]["is_gated"],
                "only_tool_gap": v["status"]["only_tool_gap"],
                "audit_notes": v["status"]["audit_notes"],
                "has_dev": v["dev"] is not None,
                "has_virgin": v["virgin"] is not None,
                "dev_roi": dhl.get("roi_pct"),
                "dev_cagr": dhl.get("cagr_pct"),
                "dev_excess_cagr": dhl.get("excess_cagr_pct"),
                "dev_sharpe": dhl.get("sharpe_ann"),
                "dev_sharpe_ex": dhl.get("sharpe_excess_ann"),
                "dev_sharpe_log_ex": dhl.get("sharpe_log_excess_ann"),
                "dev_mdd": dhl.get("peak_intraday_mdd_pct"),
                "dev_trades": dhl.get("trades_count"),
                "dev_closed_rt": dhl.get("closed_roundtrips"),
                "dev_exposure": dhl.get("exposure_pct"),
                "vir_roi": vhl.get("roi_pct"),
                "vir_cagr": vhl.get("cagr_pct"),
                "vir_excess_cagr": vhl.get("excess_cagr_pct"),
                "vir_sharpe": vhl.get("sharpe_ann"),
                "vir_sharpe_ex": vhl.get("sharpe_excess_ann"),
                "vir_sharpe_log_ex": vhl.get("sharpe_log_excess_ann"),
                "vir_mdd": vhl.get("peak_intraday_mdd_pct"),
                "vir_trades": vhl.get("trades_count"),
                "vir_closed_rt": vhl.get("closed_roundtrips"),
                "vir_exposure": vhl.get("exposure_pct"),
                "batch_dsr_eff": b_item.get("batch_dsr_n_eff_corr"),
                "batch_dsr_raw": b_item.get("batch_dsr_n_raw"),
                "warnings": v["warnings"],
                "claimed": v["claimed_performance"],
                "explicit_rules": v["rule_provenance"]["explicit_rules"][:5],
                "spark": v["series"]["spark"],
                "spark_chart": v["series"]["spark_chart"],
                "timeline": v["timeline"],
                "report_href": f"./{v['slug']}/report.html",
            }
        )

    # Batch-level dominant timeline summary (for visual timeline strip & table subheaders)
    from collections import Counter

    dev_spans = Counter(
        (r["timeline"]["dev_start"], r["timeline"]["dev_end"], r["timeline"]["dev_days"], r["timeline"]["dev_short"])
        for r in rows
        if r["timeline"].get("dev_start") and r["timeline"].get("dev_end")
    )
    vir_spans = Counter(
        (r["timeline"]["vir_start"], r["timeline"]["vir_end"], r["timeline"]["vir_days"], r["timeline"]["vir_short"])
        for r in rows
        if r["timeline"].get("vir_start") and r["timeline"].get("vir_end")
    )
    dom_dev = dev_spans.most_common(1)[0][0] if dev_spans else (None, None, 0, "")
    dom_vir = vir_spans.most_common(1)[0][0] if vir_spans else (None, None, 0, "")
    date_summary = {
        "dev_start": dom_dev[0],
        "dev_end": dom_dev[1],
        "dev_days": dom_dev[2],
        "dev_short": dom_dev[3],
        "vir_start": dom_vir[0],
        "vir_end": dom_vir[1],
        "vir_days": dom_vir[2],
        "vir_short": dom_vir[3],
        "has_dates": bool(dom_dev[0] or dom_vir[0]),
    }

    return {
        "schema": "rea-quant-leaderboard/1",
        "audit_root": str(root),
        "title": root.name,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "rf_annual_pct": round(float(rf_annual_pct), 4),
        "date_summary": date_summary,
        "funnel": {
            "total": total,
            "gated_red": gated_red,
            "gated_black": gated_black,
            "gated_yellow": gated_yellow,
            "gated_total": gated_red + gated_black,
            "replicated_dev": replicated_dev,
            "frozen": frozen_cnt,
            "virgin_pass": virgin_pass,
            "virgin_inconclusive": virgin_inconc,
            "virgin_fail": virgin_fail,
        },
        "batch_dsr": {
            "n_strategies": batch_dsr.get("n_strategies", 0),
            "n_raw": batch_dsr.get("n_raw", 0),
            "n_eff_corr": batch_dsr.get("n_eff_corr", 0.0),
            "sr_star_ann_n_raw": batch_dsr.get("sr_star_ann_n_raw", 0.0),
            "sr_star_ann_n_eff_corr": batch_dsr.get("sr_star_ann_n_eff_corr", 0.0),
            "survivors_dsr95_n_eff": batch_dsr.get("survivors_dsr95_n_eff", 0),
            "survivors_dsr95_n_raw": batch_dsr.get("survivors_dsr95_n_raw", 0),
        },
        "rows": rows,
        "_views": views,
    }
