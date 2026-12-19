"""Binance Futures Copy-Trade public portfolio fetcher and local JSON bundle loader."""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from rea_quant.ingest.reconstruct import (
    USD_STABLECOINS,
    reconcile_orders_to_positions,
    reconstruct_equity_rollback,
)
from rea_quant.schema import (
    CashflowEvent,
    CanonicalFill,
    CanonicalPosition,
    LedgerBundle,
    compute_path_sha256,
    make_canonical_id,
)

BASE_BAPI = "https://www.binance.com/bapi/futures/v1"
DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"}
RETRYABLE_BINANCE_CODES = frozenset({"11012005", "90801003", "-1003"})


def _http_get_json(url: str, timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, body: dict[str, Any], timeout: int = 20) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers=DEFAULT_HEADERS, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _is_retryable_bapi_response(res: Any) -> bool:
    if not isinstance(res, dict):
        return False
    code = str(res.get("code") or "")
    if code in RETRYABLE_BINANCE_CODES:
        return True
    if res.get("success") is False:
        msg = str(res.get("message") or "").lower()
        if any(tok in msg for tok in ("busy", "too many", "rate", "try again")):
            return True
    return False


def _http_get_json_retry(
    url: str,
    timeout: int = 20,
    max_retries: int = 6,
    base_delay: float = 1.5,
) -> dict[str, Any]:
    last_res: dict[str, Any] = {}
    for attempt in range(max_retries + 1):
        try:
            res = _http_get_json(url, timeout=timeout)
            if not _is_retryable_bapi_response(res):
                return res
            last_res = res
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                raise
        except Exception:
            if attempt == max_retries:
                raise
        time.sleep(min(15.0, base_delay * (1.6**attempt)))
    return last_res


def _http_post_json_retry(
    url: str,
    body: dict[str, Any],
    timeout: int = 20,
    max_retries: int = 8,
    base_delay: float = 1.8,
) -> dict[str, Any]:
    last_res: dict[str, Any] = {}
    for attempt in range(max_retries + 1):
        try:
            res = _http_post_json(url, body, timeout=timeout)
            if not _is_retryable_bapi_response(res):
                return res
            last_res = res
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == max_retries:
                raise
        except Exception:
            if attempt == max_retries:
                raise
        time.sleep(min(15.0, base_delay * (1.6**attempt)))
    return last_res


def fetch_binance_copy_portfolio(
    portfolio_id: str,
    out_dir: str | Path,
    sleep_sec: float = 0.45,
    order_sleep_sec: float = 1.8,
) -> Path:
    """Fetch public Binance Futures Copy-Trade lead portfolio data with rate-limit retry & completeness manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    detail = _http_get_json_retry(
        f"{BASE_BAPI}/friendly/future/copy-trade/lead-portfolio/detail?portfolioId={portfolio_id}"
    )
    (out / "detail.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False), encoding="utf-8")

    # Note: timeRange="ALL" is rejected by Binance BAPI with code 11012004 ("Invalid input")
    perfs, charts = {}, {}
    for tr in ("7D", "30D", "90D", "180D", "365D"):
        try:
            perfs[tr] = _http_get_json_retry(
                f"{BASE_BAPI}/public/future/copy-trade/lead-portfolio/performance?portfolioId={portfolio_id}&timeRange={tr}"
            )
        except Exception as exc:
            perfs[tr] = {"error": str(exc)}
        for dt in ("ROI", "PNL"):
            try:
                charts[f"{dt}_{tr}"] = _http_get_json_retry(
                    f"{BASE_BAPI}/public/future/copy-trade/lead-portfolio/chart-data?dataType={dt}&portfolioId={portfolio_id}&timeRange={tr}"
                )
            except Exception as exc:
                charts[f"{dt}_{tr}"] = {"error": str(exc)}
        time.sleep(sleep_sec)
    (out / "performance.json").write_text(json.dumps(perfs, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "charts.json").write_text(json.dumps(charts, indent=2, ensure_ascii=False), encoding="utf-8")

    # Paginate position-history
    positions: list[dict[str, Any]] = []
    seen_pos: set[tuple[Any, ...]] = set()
    pos_reported_total = 0
    pos_stopped_error: str | None = None
    for page in range(1, 100):
        res = _http_post_json_retry(
            f"{BASE_BAPI}/friendly/future/copy-trade/lead-portfolio/position-history",
            {"portfolioId": portfolio_id, "pageNumber": page, "pageSize": 50},
        )
        if str(res.get("code") or "") != "000000":
            pos_stopped_error = f"code={res.get('code')} msg={res.get('message')}"
            break
        data = res.get("data") or {}
        lst = data.get("list") or []
        pos_reported_total = max(pos_reported_total, int(data.get("total") or 0))
        if not lst:
            break
        added = 0
        for item in lst:
            k = (item.get("positionId"), item.get("opened"), item.get("closed"))
            if k not in seen_pos:
                seen_pos.add(k)
                positions.append(item)
                added += 1
        if added == 0 or (pos_reported_total and len(positions) >= pos_reported_total):
            break
        time.sleep(sleep_sec)
    (out / "positions.json").write_text(json.dumps(positions, indent=2, ensure_ascii=False), encoding="utf-8")

    # Paginate order-history via indexValue cursor with pageSize=100 & rate-limit retry
    orders: list[dict[str, Any]] = []
    seen_ord: set[tuple[Any, ...]] = set()
    idx = None
    ord_reported_total = 0
    ord_stopped_error: str | None = None
    page_size = 100
    for page_num in range(1, 160):
        body: dict[str, Any] = {"portfolioId": portfolio_id, "pageSize": page_size}
        if idx is not None:
            body["indexValue"] = idx
        else:
            body["pageNumber"] = 1
        res = _http_post_json_retry(
            f"{BASE_BAPI}/friendly/future/copy-trade/lead-portfolio/order-history", body
        )
        if str(res.get("code") or "") != "000000":
            if page_num == 1 and page_size == 100:
                page_size = 50
                body["pageSize"] = 50
                res = _http_post_json_retry(
                    f"{BASE_BAPI}/friendly/future/copy-trade/lead-portfolio/order-history", body
                )
            if str(res.get("code") or "") != "000000":
                ord_stopped_error = f"code={res.get('code')} msg={res.get('message')}"
                break
        data = res.get("data") or {}
        lst = data.get("list") or []
        ord_reported_total = max(ord_reported_total, int(data.get("total") or 0))
        new_idx = data.get("indexValue")
        if not lst:
            break
        added = 0
        for item in lst:
            k = (
                item.get("symbol"),
                item.get("side"),
                item.get("positionSide"),
                item.get("executedQty"),
                item.get("avgPrice"),
                item.get("orderTime"),
                item.get("orderUpdateTime"),
                item.get("totalPnl"),
            )
            if k not in seen_ord:
                seen_ord.add(k)
                orders.append(item)
                added += 1
        if ord_reported_total and len(orders) >= ord_reported_total:
            break
        if new_idx and new_idx != idx and added > 0:
            idx = new_idx
        else:
            break
        time.sleep(order_sleep_sec)
    (out / "orders.json").write_text(json.dumps(orders, indent=2, ensure_ascii=False), encoding="utf-8")

    # Paginate transfer-history
    transfers: list[dict[str, Any]] = []
    for page in range(1, 30):
        res = _http_post_json_retry(
            f"{BASE_BAPI}/friendly/future/copy-trade/lead-portfolio/transfer-history",
            {"portfolioId": portfolio_id, "pageNumber": page, "pageSize": 50},
        )
        if str(res.get("code") or "") != "000000":
            break
        lst = (res.get("data") or {}).get("list") or []
        if not lst:
            break
        transfers.extend(lst)
        if len(lst) < 50:
            break
        time.sleep(sleep_sec)
    (out / "transfers.json").write_text(json.dumps(transfers, indent=2, ensure_ascii=False), encoding="utf-8")

    orders_truncated = bool(ord_stopped_error or (ord_reported_total > 0 and len(orders) < ord_reported_total))
    positions_truncated = bool(pos_stopped_error or (pos_reported_total > 0 and len(positions) < pos_reported_total))
    manifest = {
        "venue": "binance_copy",
        "portfolio_id": portfolio_id,
        "fetched_at_ms": int(time.time() * 1000),
        "positions_expected_total": pos_reported_total,
        "positions_fetched": len(positions),
        "positions_truncated": positions_truncated,
        "positions_error": pos_stopped_error,
        "orders_expected_total": ord_reported_total,
        "orders_fetched": len(orders),
        "orders_truncated": orders_truncated,
        "orders_error": ord_stopped_error,
        "transfers_fetched": len(transfers),
    }
    (out / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if orders_truncated or positions_truncated:
        print(
            f"[rea-quant fetch warning] Binance pagination incomplete: "
            f"positions {len(positions)}/{pos_reported_total} (err={pos_stopped_error}), "
            f"orders {len(orders)}/{ord_reported_total} (err={ord_stopped_error})",
            file=sys.stderr,
        )
    return out


def _parse_positions_json(raw_list: list[dict[str, Any]], account_id: str) -> list[CanonicalPosition]:
    positions: list[CanonicalPosition] = []
    for item in raw_list:
        symbol = str(item.get("symbol") or "").upper()
        if not symbol:
            continue
        side_raw = str(item.get("side") or "").upper()
        direction = "LONG" if "LONG" in side_raw or side_raw == "BUY" else "SHORT"
        opened = int(item.get("opened") or 0)
        closed_val = item.get("closed")
        closed = int(closed_val) if closed_val else None
        raw_status = str(item.get("status") or "").upper()
        avg_cost = float(item.get("avgCost") or 0.0)
        avg_close = float(item.get("avgClosePrice")) if item.get("avgClosePrice") is not None else None
        closing_pnl = float(item.get("closingPnl") or 0.0)
        max_oi = float(item.get("maxOpenInterest") or item.get("closedVolume") or 0.0)
        closed_vol = float(item.get("closedVolume") or max_oi)
        lev = float(item["leverage"]) if item.get("leverage") is not None else None
        pid = str(item.get("positionId") or item.get("id") or "")

        flags: list[str] = []
        if closed is not None:
            status = "CLOSED"
        elif "PARTIALLY" in raw_status or (closed_vol > 0 and abs(closing_pnl) > 1e-9):
            status = "PARTIALLY_CLOSED"
            flags.append("partially_closed")
        else:
            status = "OPEN"

        hold_sec = ((closed - opened) / 1000.0) if closed is not None and opened else None
        peak_ntl = max_oi * avg_cost
        sign = 1.0 if direction == "LONG" else -1.0
        ret_unlev = (
            sign * ((avg_close - avg_cost) / avg_cost)
            if avg_close is not None and avg_cost > 0
            else 0.0
        )
        implied_cost = None
        if avg_close is not None and avg_cost > 0 and closed_vol > 0:
            gross_px_pnl = sign * (avg_close - avg_cost) * closed_vol
            implied_cost = gross_px_pnl - closing_pnl

        rt_id = make_canonical_id("binance_copy", account_id, pid or f"{symbol}:{opened}")
        positions.append(
            CanonicalPosition(
                round_trip_id=rt_id,
                venue="binance_copy",
                account_id=account_id,
                asset_class="crypto_perp",
                canonical_symbol=symbol,
                raw_symbol=symbol,
                direction=direction,
                status=status,
                open_ts_ms=opened,
                close_ts_ms=closed,
                hold_duration_sec=hold_sec,
                entry_order_count=0,
                exit_order_count=0,
                raw_fill_count=0,
                max_qty=max_oi,
                total_entry_qty=closed_vol,
                total_exit_qty=closed_vol,
                avg_entry_price=avg_cost,
                initial_entry_price=avg_cost,
                avg_exit_price=avg_close,
                peak_notional_usd=peak_ntl,
                gross_pnl_quote=closing_pnl,
                total_fees_quote=0.0,
                total_funding_quote=0.0,
                net_pnl_quote=closing_pnl,
                return_pct_unlev=ret_unlev,
                leverage=lev,
                native_position_id=pid,
                implied_total_cost_quote=implied_cost,
                entry_mode="UNCOVERED",
                flags=flags,
            )
        )
    positions.sort(key=lambda p: (p.open_ts_ms, p.canonical_symbol))
    return positions


def _extract_platform_summary(
    detail_data: dict[str, Any],
    perf_raw: dict[str, Any],
) -> dict[str, Any]:
    tags: list[str] = []
    if isinstance(detail_data.get("tag"), list):
        tags.extend(str(t) for t in detail_data["tag"] if t)
    if isinstance(detail_data.get("tagItemVos"), list):
        for tv in detail_data["tagItemVos"]:
            if isinstance(tv, dict) and tv.get("tagName"):
                tname = str(tv["tagName"])
                if tname not in tags:
                    tags.append(tname)
    tags_up = {t.upper() for t in tags}
    api_key_tag = "API_KEY_TRADE" in tags_up
    tradfi_tag = "TRADFI" in tags_up
    position_show = detail_data.get("positionShow")

    windows: dict[str, dict[str, Any]] = {}
    for tr, payload in (perf_raw or {}).items():
        if not isinstance(payload, dict):
            continue
        d = payload.get("data")
        if not isinstance(d, dict):
            continue
        windows[tr] = {
            "roi_pct": d.get("roi"),
            "pnl_usd": d.get("pnl"),
            "mdd_pct": d.get("mdd"),
            "win_rate_pct": d.get("winRate"),
            "sharpe": d.get("sharpRatio"),
            "total_orders": d.get("totalOrder"),
        }

    return {
        "tags": tags,
        "apiKeyTag": api_key_tag,
        "tradFiTag": tradfi_tag,
        "positionShow": position_show,
        "marginBalance": detail_data.get("marginBalance"),
        "aumAmount": detail_data.get("aumAmount"),
        "performance_windows": windows,
    }


def load_binance_copy_dir(
    data_dir: str | Path,
    name: str | None = None,
    sibling_path: str | Path | None = None,
) -> LedgerBundle:
    """Load a local Binance Copy-Trade directory (`positions.json`, `orders.json`, `transfers.json`, `detail.json`, `charts.json`, `performance.json`)."""
    root = Path(data_dir)
    detail_data: dict[str, Any] = {}
    if (root / "detail.json").exists():
        raw_detail = json.loads((root / "detail.json").read_text(encoding="utf-8"))
        detail_data = raw_detail.get("data") if isinstance(raw_detail.get("data"), dict) else raw_detail

    perf_raw: dict[str, Any] = {}
    if (root / "performance.json").exists():
        try:
            perf_raw = json.loads((root / "performance.json").read_text(encoding="utf-8"))
        except Exception:
            perf_raw = {}

    fetch_manifest: dict[str, Any] = {}
    if (root / "fetch_manifest.json").exists():
        try:
            fetch_manifest = json.loads((root / "fetch_manifest.json").read_text(encoding="utf-8"))
        except Exception:
            fetch_manifest = {}

    account_id = str(detail_data.get("leadPortfolioId") or root.name)
    slug_name = name or str(detail_data.get("nickname") or root.name)

    # Parse positions
    raw_positions = (
        json.loads((root / "positions.json").read_text(encoding="utf-8"))
        if (root / "positions.json").exists()
        else []
    )
    if isinstance(raw_positions, dict):
        raw_positions = (raw_positions.get("data") or {}).get("list") or []
    positions = _parse_positions_json(raw_positions, account_id)

    # Parse orders
    raw_orders = (
        json.loads((root / "orders.json").read_text(encoding="utf-8"))
        if (root / "orders.json").exists()
        else []
    )
    if isinstance(raw_orders, dict):
        raw_orders = (raw_orders.get("data") or {}).get("list") or []

    fills: list[CanonicalFill] = []
    for idx, item in enumerate(raw_orders):
        symbol = str(item.get("symbol") or "").upper()
        side = str(item.get("side") or "").upper()
        pside = str(item.get("positionSide") or "ONE_WAY").upper()
        otype = str(item.get("type") or "UNKNOWN").upper()
        qty = float(item.get("executedQty") or 0.0)
        price = float(item.get("avgPrice") or 0.0)
        upd_ms = int(item.get("orderUpdateTime") or item.get("orderTime") or 0)
        ord_ms = int(item["orderTime"]) if item.get("orderTime") is not None else None
        tpnl = float(item["totalPnl"]) if item.get("totalPnl") is not None else None
        lag = ((upd_ms - ord_ms) / 1000.0) if ord_ms is not None else None
        liq_role = (
            "MAKER"
            if (otype == "LIMIT" and lag is not None and lag > 0)
            else ("TAKER" if otype == "MARKET" else "UNKNOWN")
        )
        fid = make_canonical_id("binance_copy", account_id, symbol, side, pside, upd_ms, ord_ms, qty, price, idx)
        fills.append(
            CanonicalFill(
                canonical_fill_id=fid,
                venue="binance_copy",
                account_id=account_id,
                asset_class="crypto_perp",
                raw_symbol=symbol,
                canonical_symbol=symbol,
                event_type="TRADE",
                side=side,
                timestamp_ms=upd_ms,
                order_time_ms=ord_ms,
                order_type=otype,
                position_side=pside,
                qty=qty,
                price=price,
                notional_quote=qty * price,
                quote_currency=str(item.get("quoteAsset") or "USDT"),
                venue_realized_pnl=tpnl,
                liquidity_role=liq_role,
                seq_tiebreaker=idx,
                ingestion_source="binance_copy_json",
                raw_payload=item,
            )
        )

    # Parse transfers — separate non-USD/stablecoin fee deposits (e.g. BNB LEAD_FEE_DEPOSIT) from USD equity!
    cashflows: list[CashflowEvent] = []
    if (root / "transfers.json").exists():
        raw_transfers = json.loads((root / "transfers.json").read_text(encoding="utf-8"))
        if isinstance(raw_transfers, dict):
            raw_transfers = (raw_transfers.get("data") or {}).get("list") or []
        for idx, tr in enumerate(raw_transfers):
            ttype = str(tr.get("transType") or "").upper()
            coin = str(tr.get("coin") or "USDT").upper()
            amt = abs(float(tr.get("amount") or 0.0))
            if "FEE" in ttype or coin not in USD_STABLECOINS:
                ev = "FEE_DEPOSIT"
                signed = amt if "WITHDRAW" not in ttype else -amt
            elif "WITHDRAW" in ttype or "OUT" in ttype:
                ev = "WITHDRAWAL"
                signed = -amt
            else:
                ev = "DEPOSIT"
                signed = amt
            ts = int(tr.get("time") or 0)
            cashflows.append(
                CashflowEvent(
                    cashflow_id=make_canonical_id("binance_copy", account_id, ev, coin, ts, signed, idx),
                    venue="binance_copy",
                    account_id=account_id,
                    event_type=ev,
                    timestamp_ms=ts,
                    amount_quote=signed,
                    quote_currency=coin,
                    raw_payload=tr,
                )
            )

    reconcile_summary = reconcile_orders_to_positions(positions, fills)
    if fetch_manifest.get("orders_truncated"):
        reconcile_summary["orders_truncated"] = True
        reconcile_summary["orders_expected_total"] = fetch_manifest.get("orders_expected_total")

    terminal_balance = None
    if detail_data.get("marginBalance") is not None:
        try:
            terminal_balance = float(detail_data["marginBalance"])
        except (TypeError, ValueError):
            terminal_balance = None

    equity_curve = reconstruct_equity_rollback(
        positions, cashflows, terminal_balance_usd=terminal_balance
    )

    # Parse platform daily chart if available
    platform_charts: dict[str, list[dict[str, Any]]] = {}
    if (root / "charts.json").exists():
        raw_charts = json.loads((root / "charts.json").read_text(encoding="utf-8"))
        for key, val in raw_charts.items():
            if isinstance(val, dict) and isinstance(val.get("data"), list):
                platform_charts[key] = val["data"]

    # Optional sibling account positions for cross-account sync forensics
    sibling_positions: list[CanonicalPosition] = []
    sibling_name: str | None = None
    if sibling_path is not None:
        sp = Path(sibling_path)
        if sp.is_file():
            sib_raw = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(sib_raw, dict):
                sib_list = sib_raw.get("positions") or (sib_raw.get("data") or {}).get("list") or []
            else:
                sib_list = sib_raw
            sibling_name = sp.stem
            sibling_positions = _parse_positions_json(sib_list, sibling_name)
        elif sp.is_dir() and (sp / "positions.json").exists():
            sib_raw = json.loads((sp / "positions.json").read_text(encoding="utf-8"))
            sibling_name = sp.name
            sibling_positions = _parse_positions_json(sib_raw, sibling_name)

    platform_summary = _extract_platform_summary(detail_data, perf_raw)
    meta: dict[str, Any] = {
        "detail": detail_data,
        "platform_summary": platform_summary,
        "reconcile_summary": reconcile_summary,
        "platform_charts": platform_charts,
        "terminal_balance_usd": terminal_balance,
    }
    if fetch_manifest:
        meta["fetch_manifest"] = fetch_manifest
    if len(positions) > 0 and len(fills) == 0:
        meta["order_history_unavailable_reason"] = (
            "Binance Copy-Trade order-history returned 0 rows (position-only export or expired ~60d order retention window)."
        )

    return LedgerBundle(
        name=slug_name,
        venue="binance_copy",
        account_id=account_id,
        source_path=str(root),
        source_sha256=compute_path_sha256(str(root)),
        fills=fills,
        positions=positions,
        cashflows=cashflows,
        equity_curve=equity_curve,
        sibling_positions=sibling_positions,
        sibling_name=sibling_name,
        metadata=meta,
    )
