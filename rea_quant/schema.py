"""Canonical data schema unifying CEX copy-trade, DEX wallets, prediction markets, and CSVs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


def make_canonical_id(*parts: Any) -> str:
    """Create a deterministic 24-hex canonical ID from ordered components."""
    raw = "|".join("" if p is None else str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


@dataclass
class CanonicalFill:
    """Atomic execution leg (or one half of an atomically split Long<->Short flip)."""

    canonical_fill_id: str
    venue: str
    account_id: str
    asset_class: str  # crypto_perp | crypto_spot | prediction | equity | future | fx_cfd
    raw_symbol: str
    canonical_symbol: str
    event_type: str  # TRADE | SPLIT | MERGE | REDEEM | CONVERT | LIQUIDATION | EXPIRY | INITIAL_CARRY
    side: str  # BUY | SELL
    timestamp_ms: int  # Execution/update UTC epoch ms
    qty: float
    price: float
    notional_quote: float
    quote_currency: str = "USDT"
    order_time_ms: int | None = None  # Placement UTC epoch ms (enables passive-lag forensics)
    order_type: str = "UNKNOWN"  # LIMIT | MARKET | STOP | UNKNOWN
    position_effect: str = "UNKNOWN"  # OPEN | CLOSE | UNKNOWN
    position_side: str = "ONE_WAY"  # ONE_WAY | LONG | SHORT
    parent_fill_id: str | None = None
    split_leg_index: int = 0
    native_fill_id: str | None = None
    native_order_id: str | None = None
    native_position_id: str | None = None
    tx_hash: str | None = None
    market_group_id: str | None = None
    outcome_label: str | None = None
    contract_multiplier: float = 1.0
    fee_quote: float = 0.0
    fee_usd: float = 0.0
    fee_currency: str = "USD"
    base_fee_qty: float = 0.0  # Deducted from base asset qty on spot BUY (e.g. UETH feeToken)
    builder_fee_quote: float = 0.0  # Informational subset of fee_quote (never double-subtracted)
    venue_realized_pnl: float | None = None
    start_position_qty: float | None = None  # Venue pre-fill position qty (e.g. Hyperliquid startPosition)
    liquidity_role: str = "UNKNOWN"  # MAKER | TAKER | PROTOCOL | UNKNOWN
    leverage: float | None = None
    stop_loss_px: float | None = None
    take_profit_px: float | None = None
    seq_tiebreaker: int = 0
    ingestion_source: str = "unknown"
    raw_payload: dict[str, Any] = field(default_factory=dict)

    @property
    def placement_lag_sec(self) -> float | None:
        if self.order_time_ms is None:
            return None
        return (self.timestamp_ms - self.order_time_ms) / 1000.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw_payload", None)
        return d


@dataclass
class CashflowEvent:
    """Funding settlements, overnight swaps, transfers, deposits/withdrawals."""

    cashflow_id: str
    venue: str
    account_id: str
    event_type: str  # FUNDING | SWAP | DEPOSIT | WITHDRAWAL | REWARD | FEE_REBATE
    timestamp_ms: int
    amount_quote: float  # Signed: + received/inflow, - paid/outflow
    quote_currency: str = "USDT"
    canonical_symbol: str | None = None
    funding_rate: float | None = None
    position_qty_snap: float | None = None
    round_trip_id: str | None = None
    interval_end_ts_ms: int | None = None  # Non-null for daily-rolled funding buckets [ts_ms, interval_end_ts_ms)
    raw_payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("raw_payload", None)
        return d


@dataclass
class CanonicalPosition:
    """Flat-to-flat round-trip campaign (either reconstructed from fills or venue-exported)."""

    round_trip_id: str
    venue: str
    account_id: str
    asset_class: str
    canonical_symbol: str
    direction: str  # LONG | SHORT
    status: str  # CLOSED | OPEN | TRUNCATED_START | LIQUIDATED | EXPIRED_WORTHLESS
    open_ts_ms: int
    close_ts_ms: int | None
    hold_duration_sec: float | None
    entry_order_count: int
    exit_order_count: int
    raw_fill_count: int
    max_qty: float
    total_entry_qty: float
    total_exit_qty: float
    avg_entry_price: float
    avg_exit_price: float | None
    peak_notional_usd: float
    gross_pnl_quote: float
    total_fees_quote: float = 0.0
    total_funding_quote: float = 0.0
    net_pnl_quote: float = 0.0
    return_pct_unlev: float = 0.0
    leverage: float | None = None
    maker_ratio: float | None = None
    native_position_id: str | None = None
    market_group_id: str | None = None
    raw_symbol: str | None = None
    initial_entry_price: float | None = None
    implied_total_cost_quote: float | None = None
    venue_pnl_diff: float | None = None
    reconciled_fills: list[CanonicalFill] = field(default_factory=list)
    entry_mode: str = "UNKNOWN"  # PASSIVE_LIMIT | IMMEDIATE_MARKET | HYBRID | UNCOVERED
    mae_pct: float | None = None
    mfe_pct: float | None = None
    mae_mark_pct: float | None = None
    equity_at_open: float | None = None
    floating_loss_equity_pct: float | None = None
    capture_efficiency: float | None = None
    flags: list[str] = field(default_factory=list)

    @property
    def signed_dir(self) -> int:
        return 1 if self.direction == "LONG" else -1

    @property
    def entry_fills(self) -> list[CanonicalFill]:
        want = "BUY" if self.direction == "LONG" else "SELL"
        return [f for f in self.reconciled_fills if f.side == want]

    @property
    def exit_fills(self) -> list[CanonicalFill]:
        want = "SELL" if self.direction == "LONG" else "BUY"
        return [f for f in self.reconciled_fills if f.side == want]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "round_trip_id": self.round_trip_id,
            "venue": self.venue,
            "account_id": self.account_id,
            "asset_class": self.asset_class,
            "canonical_symbol": self.canonical_symbol,
            "raw_symbol": self.raw_symbol,
            "direction": self.direction,
            "status": self.status,
            "open_ts_ms": self.open_ts_ms,
            "close_ts_ms": self.close_ts_ms,
            "hold_duration_sec": self.hold_duration_sec,
            "entry_order_count": self.entry_order_count,
            "exit_order_count": self.exit_order_count,
            "raw_fill_count": self.raw_fill_count,
            "max_qty": self.max_qty,
            "total_entry_qty": self.total_entry_qty,
            "total_exit_qty": self.total_exit_qty,
            "avg_entry_price": self.avg_entry_price,
            "initial_entry_price": self.initial_entry_price,
            "avg_exit_price": self.avg_exit_price,
            "peak_notional_usd": self.peak_notional_usd,
            "gross_pnl_quote": self.gross_pnl_quote,
            "total_fees_quote": self.total_fees_quote,
            "total_funding_quote": self.total_funding_quote,
            "net_pnl_quote": self.net_pnl_quote,
            "return_pct_unlev": self.return_pct_unlev,
            "leverage": self.leverage,
            "maker_ratio": self.maker_ratio,
            "native_position_id": self.native_position_id,
            "entry_mode": self.entry_mode,
            "mae_pct": self.mae_pct,
            "mfe_pct": self.mfe_pct,
            "mae_mark_pct": self.mae_mark_pct,
            "equity_at_open": self.equity_at_open,
            "floating_loss_equity_pct": self.floating_loss_equity_pct,
            "capture_efficiency": self.capture_efficiency,
            "flags": list(self.flags),
        }


@dataclass
class EquityPoint:
    """Platform or reconstructed daily/timestamped equity, cumulative PnL & TWR index."""

    timestamp_ms: int
    equity_usd: float | None = None
    cum_pnl_usd: float | None = None
    roi_pct: float | None = None
    twr_index: float | None = None
    source: str = "reconstructed"


@dataclass
class LedgerBundle:
    """Complete canonical bundle handed to forensics, reverse-engineering, and reporting."""

    name: str
    venue: str
    account_id: str
    source_path: str
    source_sha256: str
    fills: list[CanonicalFill] = field(default_factory=list)
    positions: list[CanonicalPosition] = field(default_factory=list)
    cashflows: list[CashflowEvent] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    market_ohlcv: dict[str, Any] = field(default_factory=dict)  # symbol -> DataFrame(ts_ms,o,h,l,c,v[,funding_rate])
    market_1s: dict[str, Any] = field(default_factory=dict)  # position_id or symbol -> DataFrame(ts_ms,o,h,l,c,v,taker_buy_ratio)
    market_ohlcv_mtf: dict[str, dict[str, Any]] = field(default_factory=dict)  # tf -> {symbol -> DataFrame}
    market_funding: dict[str, Any] = field(default_factory=dict)  # symbol -> DataFrame(funding_time_ms, funding_rate[, mark_price])
    market_oi: dict[str, Any] = field(default_factory=dict)  # symbol -> DataFrame(ts_ms, open_interest_usd)
    market_manifest: dict[str, Any] = field(default_factory=dict)  # universe_manifest.json contents
    sibling_positions: list[CanonicalPosition] = field(default_factory=list)
    sibling_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def window_ms(self) -> tuple[int, int]:
        ts: list[int] = []
        for p in self.positions:
            ts.append(p.open_ts_ms)
            if p.close_ts_ms:
                ts.append(p.close_ts_ms)
        for f in self.fills:
            ts.append(f.timestamp_ms)
        if not ts:
            return (0, 0)
        return (min(ts), max(ts))

    def fingerprint_dict(self) -> dict[str, Any]:
        w0, w1 = self.window_ms
        return {
            "name": self.name,
            "venue": self.venue,
            "account_id": self.account_id,
            "source_sha256": self.source_sha256,
            "fills_count": len(self.fills),
            "positions_count": len(self.positions),
            "cashflows_count": len(self.cashflows),
            "window_ms": [w0, w1],
            "symbols_count": len({p.canonical_symbol for p in self.positions} | {f.canonical_symbol for f in self.fills}),
        }


def compute_path_sha256(path: str) -> str:
    """Compute a deterministic SHA-256 fingerprint for a file or directory of JSON/CSV inputs."""
    import os

    h = hashlib.sha256()
    if os.path.isfile(path):
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    if os.path.isdir(path):
        entries = sorted(
            fn for fn in os.listdir(path)
            if os.path.isfile(os.path.join(path, fn)) and fn.endswith((".json", ".csv", ".jsonl"))
        )
        for fn in entries:
            h.update(fn.encode("utf-8"))
            with open(os.path.join(path, fn), "rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
        return h.hexdigest()
    h.update(json.dumps({"path": path}, sort_keys=True).encode("utf-8"))
    return h.hexdigest()
