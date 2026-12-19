"""Zero-daemon local SQLite ledger persistence & OHLCV disk cache."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from rea_quant.schema import CashflowEvent, CanonicalFill, CanonicalPosition, LedgerBundle


DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS canonical_fills (
        canonical_fill_id TEXT PRIMARY KEY,
        parent_fill_id TEXT,
        split_leg_index INTEGER DEFAULT 0,
        venue TEXT NOT NULL,
        account_id TEXT NOT NULL,
        native_fill_id TEXT,
        native_order_id TEXT,
        native_position_id TEXT,
        tx_hash TEXT,
        asset_class TEXT NOT NULL,
        raw_symbol TEXT NOT NULL,
        canonical_symbol TEXT NOT NULL,
        market_group_id TEXT,
        outcome_label TEXT,
        contract_multiplier REAL DEFAULT 1.0,
        quote_currency TEXT NOT NULL,
        event_type TEXT NOT NULL,
        side TEXT NOT NULL,
        order_type TEXT,
        position_effect TEXT,
        position_side TEXT,
        order_time_ms INTEGER,
        timestamp_ms INTEGER NOT NULL,
        seq_tiebreaker INTEGER DEFAULT 0,
        qty REAL NOT NULL,
        price REAL NOT NULL,
        notional_quote REAL NOT NULL,
        fee_quote REAL DEFAULT 0.0,
        fee_usd REAL DEFAULT 0.0,
        builder_fee_quote REAL DEFAULT 0.0,
        venue_realized_pnl REAL,
        liquidity_role TEXT,
        leverage REAL,
        stop_loss_px REAL,
        take_profit_px REAL,
        ingestion_source TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cashflow_events (
        cashflow_id TEXT PRIMARY KEY,
        venue TEXT NOT NULL,
        account_id TEXT NOT NULL,
        canonical_symbol TEXT,
        event_type TEXT NOT NULL,
        timestamp_ms INTEGER NOT NULL,
        amount_quote REAL NOT NULL,
        quote_currency TEXT NOT NULL,
        funding_rate REAL,
        position_qty_snap REAL,
        round_trip_id TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS round_trips (
        round_trip_id TEXT PRIMARY KEY,
        venue TEXT NOT NULL,
        account_id TEXT NOT NULL,
        asset_class TEXT NOT NULL,
        canonical_symbol TEXT NOT NULL,
        market_group_id TEXT,
        direction TEXT NOT NULL,
        status TEXT NOT NULL,
        open_ts_ms INTEGER NOT NULL,
        close_ts_ms INTEGER,
        hold_duration_sec REAL,
        entry_order_count INTEGER NOT NULL,
        exit_order_count INTEGER NOT NULL,
        raw_fill_count INTEGER NOT NULL,
        max_qty REAL NOT NULL,
        total_entry_qty REAL NOT NULL,
        total_exit_qty REAL NOT NULL,
        avg_entry_price REAL NOT NULL,
        avg_exit_price REAL,
        peak_notional_usd REAL,
        gross_pnl_quote REAL,
        total_fees_quote REAL,
        total_funding_quote REAL,
        net_pnl_quote REAL,
        return_pct_unlev REAL,
        leverage REAL,
        maker_ratio REAL,
        native_position_id TEXT,
        entry_mode TEXT,
        mae_pct REAL,
        mfe_pct REAL,
        mae_mark_pct REAL,
        equity_at_open REAL,
        floating_loss_equity_pct REAL,
        capture_efficiency REAL,
        flags_json TEXT
    )
    """,
]


def persist_ledger_sqlite(bundle: LedgerBundle, db_path: str | Path) -> Path:
    """Persist a canonical LedgerBundle into a portable SQLite database."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    try:
        for ddl in DDL_STATEMENTS:
            conn.execute(ddl)

        fill_rows = [
            (
                f.canonical_fill_id,
                f.parent_fill_id,
                f.split_leg_index,
                f.venue,
                f.account_id,
                f.native_fill_id,
                f.native_order_id,
                f.native_position_id,
                f.tx_hash,
                f.asset_class,
                f.raw_symbol,
                f.canonical_symbol,
                f.market_group_id,
                f.outcome_label,
                f.contract_multiplier,
                f.quote_currency,
                f.event_type,
                f.side,
                f.order_type,
                f.position_effect,
                f.position_side,
                f.order_time_ms,
                f.timestamp_ms,
                f.seq_tiebreaker,
                f.qty,
                f.price,
                f.notional_quote,
                f.fee_quote,
                f.fee_usd,
                f.builder_fee_quote,
                f.venue_realized_pnl,
                f.liquidity_role,
                f.leverage,
                f.stop_loss_px,
                f.take_profit_px,
                f.ingestion_source,
            )
            for f in bundle.fills
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO canonical_fills VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )
            """,
            fill_rows,
        )

        cf_rows = [
            (
                c.cashflow_id,
                c.venue,
                c.account_id,
                c.canonical_symbol,
                c.event_type,
                c.timestamp_ms,
                c.amount_quote,
                c.quote_currency,
                c.funding_rate,
                c.position_qty_snap,
                c.round_trip_id,
            )
            for c in bundle.cashflows
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO cashflow_events VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            cf_rows,
        )

        pos_rows = [
            (
                p.round_trip_id,
                p.venue,
                p.account_id,
                p.asset_class,
                p.canonical_symbol,
                p.market_group_id,
                p.direction,
                p.status,
                p.open_ts_ms,
                p.close_ts_ms,
                p.hold_duration_sec,
                p.entry_order_count,
                p.exit_order_count,
                p.raw_fill_count,
                p.max_qty,
                p.total_entry_qty,
                p.total_exit_qty,
                p.avg_entry_price,
                p.avg_exit_price,
                p.peak_notional_usd,
                p.gross_pnl_quote,
                p.total_fees_quote,
                p.total_funding_quote,
                p.net_pnl_quote,
                p.return_pct_unlev,
                p.leverage,
                p.maker_ratio,
                p.native_position_id,
                p.entry_mode,
                p.mae_pct,
                p.mfe_pct,
                p.mae_mark_pct,
                p.equity_at_open,
                p.floating_loss_equity_pct,
                p.capture_efficiency,
                json.dumps(p.flags),
            )
            for p in bundle.positions
        ]
        conn.executemany(
            """
            INSERT OR REPLACE INTO round_trips VALUES (
                ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
            )
            """,
            pos_rows,
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def load_ledger_sqlite(pkg_or_db_path: str | Path, name: str | None = None) -> LedgerBundle:
    """Reload a canonical LedgerBundle from a dissected package directory's `ledger.sqlite`."""
    p = Path(pkg_or_db_path)
    db_path = (p / "ledger.sqlite") if p.is_dir() else p
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite ledger not found: {db_path}")

    from rea_quant.ingest.reconstruct import reconstruct_equity_rollback
    from rea_quant.schema import compute_path_sha256

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        positions: list[CanonicalPosition] = []
        for r in conn.execute("SELECT * FROM round_trips ORDER BY open_ts_ms ASC"):
            flags = json.loads(r["flags_json"]) if r["flags_json"] else []
            positions.append(
                CanonicalPosition(
                    round_trip_id=str(r["round_trip_id"]),
                    venue=str(r["venue"]),
                    account_id=str(r["account_id"]),
                    asset_class=str(r["asset_class"]),
                    canonical_symbol=str(r["canonical_symbol"]),
                    market_group_id=r["market_group_id"],
                    direction=str(r["direction"]),
                    status=str(r["status"]),
                    open_ts_ms=int(r["open_ts_ms"]),
                    close_ts_ms=int(r["close_ts_ms"]) if r["close_ts_ms"] is not None else None,
                    hold_duration_sec=float(r["hold_duration_sec"]) if r["hold_duration_sec"] is not None else None,
                    entry_order_count=int(r["entry_order_count"]),
                    exit_order_count=int(r["exit_order_count"]),
                    raw_fill_count=int(r["raw_fill_count"]),
                    max_qty=float(r["max_qty"]),
                    total_entry_qty=float(r["total_entry_qty"]),
                    total_exit_qty=float(r["total_exit_qty"]),
                    avg_entry_price=float(r["avg_entry_price"]),
                    avg_exit_price=float(r["avg_exit_price"]) if r["avg_exit_price"] is not None else None,
                    peak_notional_usd=float(r["peak_notional_usd"] or 0.0),
                    gross_pnl_quote=float(r["gross_pnl_quote"] or 0.0),
                    total_fees_quote=float(r["total_fees_quote"] or 0.0),
                    total_funding_quote=float(r["total_funding_quote"] or 0.0),
                    net_pnl_quote=float(r["net_pnl_quote"] or 0.0),
                    return_pct_unlev=float(r["return_pct_unlev"] or 0.0),
                    leverage=float(r["leverage"]) if r["leverage"] is not None else None,
                    maker_ratio=float(r["maker_ratio"]) if r["maker_ratio"] is not None else None,
                    native_position_id=r["native_position_id"],
                    entry_mode=str(r["entry_mode"] or "UNKNOWN"),
                    mae_pct=float(r["mae_pct"]) if r["mae_pct"] is not None else None,
                    mfe_pct=float(r["mfe_pct"]) if r["mfe_pct"] is not None else None,
                    mae_mark_pct=float(r["mae_mark_pct"]) if r["mae_mark_pct"] is not None else None,
                    equity_at_open=float(r["equity_at_open"]) if r["equity_at_open"] is not None else None,
                    floating_loss_equity_pct=(
                        float(r["floating_loss_equity_pct"]) if r["floating_loss_equity_pct"] is not None else None
                    ),
                    capture_efficiency=float(r["capture_efficiency"]) if r["capture_efficiency"] is not None else None,
                    flags=list(flags),
                )
            )
        fills: list[CanonicalFill] = []
        for r in conn.execute("SELECT * FROM canonical_fills ORDER BY timestamp_ms ASC, seq_tiebreaker ASC"):
            fills.append(
                CanonicalFill(
                    canonical_fill_id=str(r["canonical_fill_id"]),
                    parent_fill_id=r["parent_fill_id"],
                    split_leg_index=int(r["split_leg_index"] or 0),
                    venue=str(r["venue"]),
                    account_id=str(r["account_id"]),
                    native_fill_id=r["native_fill_id"],
                    native_order_id=r["native_order_id"],
                    native_position_id=r["native_position_id"],
                    tx_hash=r["tx_hash"],
                    asset_class=str(r["asset_class"]),
                    raw_symbol=str(r["raw_symbol"]),
                    canonical_symbol=str(r["canonical_symbol"]),
                    market_group_id=r["market_group_id"],
                    outcome_label=r["outcome_label"],
                    contract_multiplier=float(r["contract_multiplier"] or 1.0),
                    quote_currency=str(r["quote_currency"]),
                    event_type=str(r["event_type"]),
                    side=str(r["side"]),
                    order_type=str(r["order_type"] or "UNKNOWN"),
                    position_effect=str(r["position_effect"] or "UNKNOWN"),
                    position_side=str(r["position_side"] or "ONE_WAY"),
                    order_time_ms=int(r["order_time_ms"]) if r["order_time_ms"] is not None else None,
                    timestamp_ms=int(r["timestamp_ms"]),
                    seq_tiebreaker=int(r["seq_tiebreaker"] or 0),
                    qty=float(r["qty"]),
                    price=float(r["price"]),
                    notional_quote=float(r["notional_quote"]),
                    fee_quote=float(r["fee_quote"] or 0.0),
                    fee_usd=float(r["fee_usd"] or 0.0),
                    builder_fee_quote=float(r["builder_fee_quote"] or 0.0),
                    venue_realized_pnl=float(r["venue_realized_pnl"]) if r["venue_realized_pnl"] is not None else None,
                    liquidity_role=str(r["liquidity_role"] or "UNKNOWN"),
                    leverage=float(r["leverage"]) if r["leverage"] is not None else None,
                    stop_loss_px=float(r["stop_loss_px"]) if r["stop_loss_px"] is not None else None,
                    take_profit_px=float(r["take_profit_px"]) if r["take_profit_px"] is not None else None,
                    ingestion_source=str(r["ingestion_source"]),
                )
            )
        cashflows: list[CashflowEvent] = []
        for r in conn.execute("SELECT * FROM cashflow_events ORDER BY timestamp_ms ASC"):
            cashflows.append(
                CashflowEvent(
                    cashflow_id=str(r["cashflow_id"]),
                    venue=str(r["venue"]),
                    account_id=str(r["account_id"]),
                    canonical_symbol=r["canonical_symbol"],
                    event_type=str(r["event_type"]),
                    timestamp_ms=int(r["timestamp_ms"]),
                    amount_quote=float(r["amount_quote"]),
                    quote_currency=str(r["quote_currency"]),
                    funding_rate=float(r["funding_rate"]) if r["funding_rate"] is not None else None,
                    position_qty_snap=float(r["position_qty_snap"]) if r["position_qty_snap"] is not None else None,
                    round_trip_id=r["round_trip_id"],
                )
            )
    finally:
        conn.close()

    venue = positions[0].venue if positions else (fills[0].venue if fills else "sqlite")
    acc = positions[0].account_id if positions else (fills[0].account_id if fills else "sqlite")
    b_name = name or (p.name if p.is_dir() else db_path.stem)
    init_eq = next((pos.equity_at_open for pos in positions if pos.equity_at_open and pos.equity_at_open > 0), 10_000.0)
    eq_curve = reconstruct_equity_rollback(positions, cashflows, initial_balance_usd=float(init_eq))
    return LedgerBundle(
        name=b_name,
        venue=venue,
        account_id=acc,
        source_path=str(p),
        source_sha256=compute_path_sha256(str(db_path)),
        fills=fills,
        positions=positions,
        cashflows=cashflows,
        equity_curve=eq_curve,
    )


def save_ohlcv_cache(df: pd.DataFrame, cache_root: str | Path, venue: str, symbol: str, tf: str) -> Path:
    """Save normalized OHLCV dataframe into a clean partitioned gzipped CSV cache."""
    out_dir = Path(cache_root) / f"venue={venue}" / f"symbol={symbol}" / f"tf={tf}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "bars.csv.gz"
    df.sort_values("ts_ms").drop_duplicates(subset=["ts_ms"]).to_csv(
        out_file, index=False, compression="gzip"
    )
    return out_file


def load_ohlcv_cache(cache_root: str | Path, venue: str, symbol: str, tf: str) -> pd.DataFrame | None:
    path = Path(cache_root) / f"venue={venue}" / f"symbol={symbol}" / f"tf={tf}" / "bars.csv.gz"
    if not path.exists():
        return None
    return pd.read_csv(path, compression="gzip")


def default_cache_dir() -> Path:
    root = os.environ.get("REA_QUANT_CACHE_DIR")
    if root:
        return Path(root)
    return Path.home() / ".rea-quant" / "cache"
