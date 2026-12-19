"""Auto-detecting CSV ingestion adapters for Generic, Binance Spot/Futures, OKX, Bybit, IBKR, Tradovate, and MT5."""

from __future__ import annotations

import csv
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rea_quant.ingest.reconstruct import reconstruct_equity_rollback, reconstruct_round_trips_from_fills
from rea_quant.schema import (
    CanonicalFill,
    LedgerBundle,
    compute_path_sha256,
    make_canonical_id,
)

_NUM_UNIT_RE = re.compile(r"^\s*([+-]?[\d,]+(?:\.\d+)?)\s*([A-Za-z0-9_]*)\s*$")


def _parse_num_and_unit(val: Any) -> tuple[float, str]:
    s = str(val or "").strip()
    if not s:
        return 0.0, ""
    m = _NUM_UNIT_RE.match(s)
    if not m:
        return float(s.replace(",", "")), ""
    return float(m.group(1).replace(",", "")), m.group(2).upper()


def _parse_timestamp_ms(val: Any) -> int:
    s = str(val or "").strip()
    if not s:
        return 0
    if s.isdigit():
        iv = int(s)
        if iv > 10**14:
            return iv // 1000  # microseconds -> ms
        if iv < 10**11:
            return iv * 1000  # seconds -> ms
        return iv
    # Try common broker formats
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y/%m/%d %H:%M:%S",
        "%Y.%m.%d %H:%M:%S",
        "%Y%m%d;%H%M%S",
        "%m/%d/%Y %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    # Fallback ISO parser
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _detect_csv_format(headers: list[str]) -> str:
    hset = {h.strip().lower() for h in headers}
    if {"timestamp_ms", "symbol", "side", "price", "qty"}.issubset(hset):
        return "canonical_csv"
    if {"date(utc)", "pair", "executed"}.issubset(hset):
        return "binance_spot_csv"
    if {"date(utc)", "symbol", "realized profit"}.issubset(hset):
        return "binance_futures_csv"
    if {"instrument", "filled amount"}.issubset(hset) or {"order time", "avg. filled price"}.issubset(hset):
        return "okx_csv"
    if {"exec price", "exec qty"}.issubset(hset):
        return "bybit_csv"
    if {"ibexecid", "tradeprice"}.issubset(hset) or {"buy/sell", "tradeprice"}.issubset(hset):
        return "ibkr_flex_csv"
    if {"contract", "b/s", "fill id"}.issubset(hset) or {"contract", "b/s", "qty"}.issubset(hset):
        return "tradovate_fills_csv"
    if {"deal", "volume", "s/l"}.issubset(hset) or {"ticket", "volume", "s/l"}.issubset(hset):
        return "mt5_csv"
    return "generic_csv"


def _col(row: dict[str, str], *aliases: str, default: str = "") -> str:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for a in aliases:
        if a.lower() in lower_map and lower_map[a.lower()] != "":
            return lower_map[a.lower()]
    return default


def load_csv_ledger(
    csv_path: str | Path,
    name: str | None = None,
    initial_balance_usd: float | None = None,
) -> LedgerBundle:
    """Load fills from any supported CEX/broker/canonical CSV and reconstruct flat-to-flat positions."""
    path = Path(csv_path)
    text = path.read_text(encoding="utf-8-sig")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"Empty CSV file: {path}")

    # Detect delimiter
    sample = "\n".join(lines[:5])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    reader = csv.DictReader(lines, dialect=dialect)
    headers = reader.fieldnames or []
    fmt = _detect_csv_format(headers)
    slug = name or path.stem
    fills: list[CanonicalFill] = []

    for idx, row in enumerate(reader):
        if fmt == "mt5_csv" and _col(row, "type").lower() in ("balance", "credit"):
            continue
        if fmt == "bybit_csv" and _col(row, "exec type").lower() in ("funding",):
            continue

        raw_sym = _col(row, "symbol", "pair", "instrument", "contract").upper()
        if not raw_sym:
            continue

        side_raw = _col(row, "side", "b/s", "buy/sell", "type").upper()
        if side_raw in ("B", "BUY", "LONG", "BOT"):
            side = "BUY"
        elif side_raw in ("S", "A", "SELL", "SHORT", "SLD"):
            side = "SELL"
        else:
            # IBKR signed quantity fallback
            q_try, _ = _parse_num_and_unit(_col(row, "qty", "quantity", "executed", "filled amount", "exec qty", "volume"))
            side = "BUY" if q_try >= 0 else "SELL"

        qty_raw, _ = _parse_num_and_unit(
            _col(row, "qty", "quantity", "executed", "filled amount", "exec qty", "volume")
        )
        qty = abs(qty_raw)
        price, _ = _parse_num_and_unit(
            _col(row, "price", "avg. filled price", "exec price", "tradeprice", "avg_price")
        )
        fee_val, fee_unit = _parse_num_and_unit(
            _col(row, "fee", "fee paid", "ibcommission", "commission", "fee_quote", default="0")
        )
        fee_quote = abs(fee_val)
        if fee_unit and raw_sym.startswith(fee_unit) and price > 0:
            fee_quote = fee_quote * price

        ts_ms = _parse_timestamp_ms(
            _col(row, "timestamp_ms", "date(utc)", "exec time", "order time", "time", "datetime", "timestamp", "fill time", "created time")
        )
        ord_ms_raw = _col(row, "order_time_ms", "order time")
        ord_ms = _parse_timestamp_ms(ord_ms_raw) if ord_ms_raw else None
        if ord_ms == ts_ms:
            ord_ms = None

        otype = _col(row, "order_type", "order type", default="UNKNOWN").upper()
        role = _col(row, "liquidity_role", "role", default="UNKNOWN").upper()
        if role not in ("MAKER", "TAKER", "PROTOCOL", "UNKNOWN"):
            role = "UNKNOWN"
        pside = _col(row, "position_side", "position side", default="ONE_WAY").upper()
        mult = float(_col(row, "contract_multiplier", "multiplier", default="1.0"))
        sl_raw = _col(row, "stop_loss_px", "s/l")
        tp_raw = _col(row, "take_profit_px", "t/p")
        sl_px = float(sl_raw) if sl_raw and sl_raw != "0" else None
        tp_px = float(tp_raw) if tp_raw and tp_raw != "0" else None
        rpnl_raw = _col(row, "realized profit", "fifopnlrealized", "pnl", "profit")
        rpnl = float(rpnl_raw.replace(",", "")) if rpnl_raw else None
        oid = _col(row, "native_order_id", "order id", "order_id", "iborderid") or None
        fid = _col(row, "native_fill_id", "trade id", "exec id", "fill id", "ibexecid", "deal", "ticket") or str(idx)
        asset_cls = _col(row, "asset_class", default="crypto_perp" if fmt in ("binance_futures_csv", "okx_csv", "bybit_csv") else "generic")
        quote_ccy = _col(row, "quote_currency", "quote asset", "currency", default="USDT").upper()

        fills.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id(fmt, slug, fid, idx),
                venue=fmt.replace("_csv", ""),
                account_id=slug,
                asset_class=asset_cls,
                raw_symbol=raw_sym,
                canonical_symbol=raw_sym.replace("-", "").replace("/", ""),
                event_type="TRADE",
                side=side,
                order_type=otype,
                position_side=pside,
                timestamp_ms=ts_ms,
                order_time_ms=ord_ms,
                qty=qty,
                price=price,
                notional_quote=qty * price * mult,
                contract_multiplier=mult,
                quote_currency=quote_ccy,
                fee_quote=fee_quote,
                fee_usd=fee_quote,
                venue_realized_pnl=rpnl,
                liquidity_role=role,
                native_fill_id=fid,
                native_order_id=oid,
                stop_loss_px=sl_px,
                take_profit_px=tp_px,
                seq_tiebreaker=idx,
                ingestion_source=fmt,
                raw_payload=dict(row),
            )
        )

    norm_fills, positions = reconstruct_round_trips_from_fills(fills)
    equity_curve = reconstruct_equity_rollback(
        positions, [], initial_balance_usd=initial_balance_usd
    )
    return LedgerBundle(
        name=slug,
        venue=fmt.replace("_csv", ""),
        account_id=slug,
        source_path=str(path),
        source_sha256=compute_path_sha256(str(path)),
        fills=norm_fills,
        positions=positions,
        cashflows=[],
        equity_curve=equity_curve,
        metadata={"detected_csv_format": fmt},
    )
