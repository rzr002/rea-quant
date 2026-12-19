"""Canonical round-trip reconstruction, logical-order aggregation, order-to-position reconciliation & transfer-adjusted equity rollback."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any

from rea_quant.schema import (
    CashflowEvent,
    CanonicalFill,
    CanonicalPosition,
    EquityPoint,
    make_canonical_id,
)

USD_STABLECOINS = frozenset({"USD", "USDT", "USDC", "FDUSD", "BUSD", "TUSD", "DAI", "USDE"})
PROTOCOL_INCOME_TYPES = frozenset({"REWARD", "MAKER_REBATE", "TAKER_REBATE", "YIELD", "FEE_REBATE", "INCENTIVE"})


@dataclass
class LogicalOrder:
    """Order-level aggregation collapsing CLOB partial fills sharing `native_order_id`."""

    order_key: str
    venue: str
    account_id: str
    canonical_symbol: str
    side: str
    order_type: str
    liquidity_role: str
    exec_kind: str  # PURE_MAKER_LIMIT | PARTIAL_CROSS_THEN_REST_LIMIT | PURE_TAKER_CROSS | UNKNOWN
    qty: float
    vwap: float
    notional_quote: float
    t_start_ms: int
    t_end_ms: int
    order_time_ms: int | None
    maker_notional_share: float
    n_raw_fills: int
    fee_quote: float
    fills: list[CanonicalFill]

    @property
    def placement_lag_sec(self) -> float | None:
        if self.order_time_ms is None:
            return None
        return (self.t_start_ms - self.order_time_ms) / 1000.0


def aggregate_fills_to_logical_orders(
    fills: list[CanonicalFill],
    gap_ms: int = 1000,
    price_rel_tol: float = 1e-6,
) -> list[LogicalOrder]:
    """Aggregate partial fills by `native_order_id` (or tight same-price/same-second fallback).

    Preserves distinct resting price ladder rungs swept within the same second (different prices),
    and preserves distinct TWAP clips spaced >`gap_ms` apart, while collapsing 100+ CLOB partial
    fills of a single `oid` into 1 logical order.
    """
    if not fills:
        return []

    by_oid: dict[tuple[str, str, str, str, str], list[CanonicalFill]] = defaultdict(list)
    no_oid: list[CanonicalFill] = []
    for f in fills:
        if f.native_order_id:
            by_oid[(f.venue, f.account_id, f.canonical_symbol, f.side, str(f.native_order_id))].append(f)
        else:
            no_oid.append(f)

    groups: list[tuple[str, list[CanonicalFill]]] = []
    for k, grp in by_oid.items():
        grp.sort(key=lambda x: (x.timestamp_ms, x.seq_tiebreaker))
        groups.append((f"oid:{k[4]}", grp))

    if no_oid:
        no_oid.sort(key=lambda x: (x.canonical_symbol, x.side, x.order_type, x.timestamp_ms, x.price, x.seq_tiebreaker))
        cur_grp: list[CanonicalFill] = [no_oid[0]]
        for f in no_oid[1:]:
            prev = cur_grp[-1]
            same_key = (
                f.canonical_symbol == prev.canonical_symbol
                and f.side == prev.side
                and f.order_type == prev.order_type
            )
            px_close = abs(f.price - prev.price) <= max(1e-12, abs(prev.price) * price_rel_tol)
            ts_close = abs(f.timestamp_ms - prev.timestamp_ms) <= gap_ms
            ord_close = (
                f.order_time_ms is None
                or prev.order_time_ms is None
                or abs(f.order_time_ms - prev.order_time_ms) <= gap_ms
            )
            if same_key and px_close and ts_close and ord_close:
                cur_grp.append(f)
            else:
                groups.append((f"cluster:{len(groups)}", cur_grp))
                cur_grp = [f]
        groups.append((f"cluster:{len(groups)}", cur_grp))

    orders: list[LogicalOrder] = []
    for okey, grp in groups:
        tot_qty = sum(x.qty for x in grp)
        tot_ntl = sum(x.notional_quote for x in grp)
        vwap = (sum(x.qty * x.price for x in grp) / tot_qty) if tot_qty > 1e-12 else (grp[0].price if grp else 0.0)
        maker_ntl = sum(x.notional_quote for x in grp if x.liquidity_role == "MAKER")
        taker_ntl = sum(x.notional_quote for x in grp if x.liquidity_role == "TAKER")
        known_ntl = maker_ntl + taker_ntl
        maker_share = (maker_ntl / known_ntl) if known_ntl > 1e-12 else 0.0

        ord_times = [x.order_time_ms for x in grp if x.order_time_ms is not None]
        ord_ms = min(ord_times) if ord_times else None
        t_start = min(x.timestamp_ms for x in grp)
        t_end = max(x.timestamp_ms for x in grp)
        otypes = {(x.order_type or "UNKNOWN").upper() for x in grp}

        if known_ntl > 1e-12:
            if maker_share >= 0.999:
                exec_kind = "PURE_MAKER_LIMIT"
                otype = "LIMIT"
                role = "MAKER"
            elif maker_share <= 0.001:
                exec_kind = "PURE_TAKER_CROSS"
                otype = "MARKET" if "MARKET" in otypes else ("LIMIT" if "LIMIT" in otypes else "MARKET")
                role = "TAKER"
            else:
                exec_kind = "PARTIAL_CROSS_THEN_REST_LIMIT"
                otype = "LIMIT"
                role = "MAKER" if maker_share >= 0.5 else "TAKER"
        else:
            otype = "LIMIT" if "LIMIT" in otypes else ("MARKET" if "MARKET" in otypes else "UNKNOWN")
            role = grp[0].liquidity_role
            exec_kind = "PURE_MAKER_LIMIT" if otype == "LIMIT" else ("PURE_TAKER_CROSS" if otype == "MARKET" else "UNKNOWN")

        orders.append(
            LogicalOrder(
                order_key=okey,
                venue=grp[0].venue,
                account_id=grp[0].account_id,
                canonical_symbol=grp[0].canonical_symbol,
                side=grp[0].side,
                order_type=otype,
                liquidity_role=role,
                exec_kind=exec_kind,
                qty=tot_qty,
                vwap=vwap,
                notional_quote=tot_ntl,
                t_start_ms=t_start,
                t_end_ms=t_end,
                order_time_ms=ord_ms,
                maker_notional_share=maker_share,
                n_raw_fills=len(grp),
                fee_quote=sum(x.fee_quote for x in grp),
                fills=grp,
            )
        )

    orders.sort(key=lambda o: (o.t_start_ms, o.order_key))
    return orders


def _group_order_count(fills: list[CanonicalFill], gap_ms: int = 1000) -> int:
    """Group micro partial fills sharing an order_id (or tight same-price cluster) into logical orders."""
    return len(aggregate_fills_to_logical_orders(fills, gap_ms=gap_ms))


def classify_entry_mode(entry_fills: list[CanonicalFill], open_ts_ms: int) -> str:
    """Classify entry execution mode from logical orders, order types, and placement-to-update lag."""
    if not entry_fills:
        return "UNCOVERED"
    logical = aggregate_fills_to_logical_orders(entry_fills)
    n_limit_passive = 0
    n_market_or_imm = 0
    n_post_open_limit = 0
    for o in logical:
        ot = (o.order_type or "UNKNOWN").upper()
        lag = o.placement_lag_sec
        if o.exec_kind == "PARTIAL_CROSS_THEN_REST_LIMIT":
            # A single GTC limit order that crossed 1 level then rested is limit-dominant, not market
            if o.maker_notional_share >= 0.50:
                n_limit_passive += 1
            else:
                n_market_or_imm += 1
        elif ot == "LIMIT":
            if lag is not None and lag > 0:
                n_limit_passive += 1
                if o.order_time_ms is not None and o.order_time_ms > open_ts_ms + 1000:
                    n_post_open_limit += 1
            elif o.liquidity_role == "MAKER" or o.maker_notional_share >= 0.50:
                n_limit_passive += 1
            else:
                n_market_or_imm += 1
        elif ot == "MARKET" or o.liquidity_role == "TAKER":
            n_market_or_imm += 1
        elif o.liquidity_role == "MAKER":
            n_limit_passive += 1

    if n_limit_passive > 0 and n_market_or_imm == 0:
        return "PASSIVE_LIMIT_SCALED" if n_post_open_limit > 0 else "PASSIVE_LIMIT"
    if n_limit_passive == 0 and n_market_or_imm > 0:
        return "IMMEDIATE_MARKET"
    if n_limit_passive > 0 and n_market_or_imm > 0:
        return "HYBRID"
    return "UNKNOWN"


def reconstruct_round_trips_from_fills(
    fills: list[CanonicalFill],
    cashflows: list[CashflowEvent] | None = None,
    allow_short: bool | None = None,
    initial_positions: dict[str, float] | None = None,
) -> tuple[list[CanonicalFill], list[CanonicalPosition]]:
    """Reconstruct flat-to-flat round-trip positions from atomic fills.

    Handles:
    - Deterministic tie-breaking on equal timestamps
    - Zero-settlement exits (`avg_exit == 0.0` handled explicitly, never falsy-zero!)
    - Long-only inventory enforcement (`allow_short=False` for `prediction` / `crypto_spot`)
    - Truncated-start `start_position_qty` / `initial_positions` seeding (Hyperliquid)
    - Base-asset spot fee deduction (`base_fee_qty`) so full sells close cleanly to `0.0`
    - Atomic splitting of single-fill Long<->Short flips (on margin/perp books)
    - Order-level grouping (partial fills != scale-ins)
    - Hourly AND daily-aggregated (`interval_end_ts_ms`) funding/swap attribution
    """
    if not fills:
        return [], []

    ordered = sorted(
        fills,
        key=lambda f: (
            f.timestamp_ms,
            f.seq_tiebreaker,
            0 if f.position_effect == "OPEN" else 1,
            f.canonical_fill_id,
        ),
    )

    normalized_fills: list[CanonicalFill] = []
    positions: list[CanonicalPosition] = []

    by_book: dict[tuple[str, str, str, str], list[CanonicalFill]] = defaultdict(list)
    for f in ordered:
        by_book[(f.venue, f.account_id, f.canonical_symbol, f.position_side)].append(f)

    eps = 1e-10
    for (venue, account_id, symbol, _pside), book_fills in by_book.items():
        book_asset_class = book_fills[0].asset_class
        book_allow_short = (
            allow_short
            if allow_short is not None
            else (book_asset_class not in ("prediction", "crypto_spot"))
        )

        running_qty = 0.0  # signed: >0 long, <0 short
        cur_fills: list[CanonicalFill] = []
        cur_flags: list[str] = []
        max_abs_qty = 0.0
        entry_qty_sum = 0.0
        entry_val_sum = 0.0
        exit_qty_sum = 0.0
        exit_val_sum = 0.0
        open_ts_ms = 0
        direction = "LONG"
        mult = book_fills[0].contract_multiplier or 1.0
        truncated_start_active = False

        # Check explicit initial carry or earliest fill's venue startPosition
        seed_qty = 0.0
        if initial_positions and symbol in initial_positions:
            seed_qty = float(initial_positions[symbol])
        elif book_fills[0].start_position_qty is not None and abs(book_fills[0].start_position_qty) > 1e-8:
            seed_qty = float(book_fills[0].start_position_qty)

        if abs(seed_qty) > 1e-8:
            f0 = book_fills[0]
            running_qty = seed_qty
            direction = "LONG" if seed_qty > 0 else "SHORT"
            open_ts_ms = f0.timestamp_ms
            max_abs_qty = abs(seed_qty)
            entry_qty_sum = abs(seed_qty)
            entry_val_sum = abs(seed_qty) * f0.price
            cur_flags.append("mid_position_truncated_open")
            truncated_start_active = True

        def _flush_position(status: str, close_ts_ms: int | None) -> None:
            nonlocal running_qty, cur_fills, cur_flags, max_abs_qty, entry_qty_sum, entry_val_sum
            nonlocal exit_qty_sum, exit_val_sum, open_ts_ms, direction, truncated_start_active
            if not cur_fills or entry_qty_sum <= eps:
                cur_fills = []
                cur_flags = []
                truncated_start_active = False
                return
            avg_entry = entry_val_sum / entry_qty_sum
            avg_exit = (exit_val_sum / exit_qty_sum) if exit_qty_sum > eps else None
            sign = 1.0 if direction == "LONG" else -1.0
            matched_qty = min(entry_qty_sum, exit_qty_sum)
            # CRITICAL: explicit `is not None` check — NEVER `(avg_exit or avg_entry)` because 0.0 is valid!
            gross_pnl = (
                sign * (avg_exit - avg_entry) * matched_qty * mult
                if avg_exit is not None
                else 0.0
            )
            fees = sum(x.fee_quote for x in cur_fills)
            entry_side = "BUY" if direction == "LONG" else "SELL"
            e_fills = [x for x in cur_fills if x.side == entry_side]
            x_fills = [x for x in cur_fills if x.side != entry_side]
            maker_notional = sum(x.notional_quote for x in cur_fills if x.liquidity_role == "MAKER")
            known_role_notional = sum(
                x.notional_quote for x in cur_fills if x.liquidity_role in ("MAKER", "TAKER")
            )
            maker_ratio = (maker_notional / known_role_notional) if known_role_notional > eps else None
            peak_ntl = max_abs_qty * avg_entry * mult
            denom = entry_val_sum * mult
            hold_sec = ((close_ts_ms - open_ts_ms) / 1000.0) if close_ts_ms is not None else None
            lev_vals = [x.leverage for x in cur_fills if x.leverage is not None]
            rt_id = make_canonical_id(venue, account_id, symbol, open_ts_ms, cur_fills[0].canonical_fill_id)
            venue_pnl_vals = [x.venue_realized_pnl for x in cur_fills if x.venue_realized_pnl is not None]
            venue_pnl_sum = sum(venue_pnl_vals) if venue_pnl_vals else None
            # For mid-position truncated opens where pre-window entry VWAP is unobserved, trust venue realized PnL
            if truncated_start_active and venue_pnl_sum is not None and status != "OPEN":
                gross_pnl = venue_pnl_sum
            venue_diff = (gross_pnl - venue_pnl_sum) if venue_pnl_sum is not None else None
            ret_unlev = (gross_pnl / denom) if denom > eps else 0.0
            init_px = e_fills[0].price if e_fills else avg_entry

            positions.append(
                CanonicalPosition(
                    round_trip_id=rt_id,
                    venue=venue,
                    account_id=account_id,
                    asset_class=cur_fills[0].asset_class,
                    canonical_symbol=symbol,
                    raw_symbol=cur_fills[0].raw_symbol,
                    direction=direction,
                    status=status,
                    open_ts_ms=open_ts_ms,
                    close_ts_ms=close_ts_ms,
                    hold_duration_sec=hold_sec,
                    entry_order_count=_group_order_count(e_fills),
                    exit_order_count=_group_order_count(x_fills),
                    raw_fill_count=len(cur_fills),
                    max_qty=max_abs_qty,
                    total_entry_qty=entry_qty_sum,
                    total_exit_qty=exit_qty_sum,
                    avg_entry_price=avg_entry,
                    initial_entry_price=init_px,
                    avg_exit_price=avg_exit,
                    peak_notional_usd=peak_ntl,
                    gross_pnl_quote=gross_pnl,
                    total_fees_quote=fees,
                    total_funding_quote=0.0,
                    net_pnl_quote=gross_pnl - fees,
                    return_pct_unlev=ret_unlev,
                    leverage=(max(lev_vals) if lev_vals else None),
                    maker_ratio=maker_ratio,
                    market_group_id=cur_fills[0].market_group_id,
                    venue_pnl_diff=venue_diff,
                    reconciled_fills=list(cur_fills),
                    entry_mode=classify_entry_mode(e_fills, open_ts_ms),
                    flags=list(dict.fromkeys(cur_flags)),
                )
            )
            running_qty = 0.0
            cur_fills = []
            cur_flags = []
            max_abs_qty = 0.0
            entry_qty_sum = 0.0
            entry_val_sum = 0.0
            exit_qty_sum = 0.0
            exit_val_sum = 0.0
            truncated_start_active = False

        for f in book_fills:
            # Spot base-asset fees deduct from credited inventory on BUY fills
            net_buy_qty = max(0.0, f.qty - f.base_fee_qty) if (f.side == "BUY" and f.base_fee_qty > 0) else f.qty
            delta = net_buy_qty if f.side == "BUY" else -f.qty
            mult = f.contract_multiplier or 1.0

            # Long-only asset guard (prediction markets / crypto spot): NEVER flip into phantom SHORT!
            if not book_allow_short and delta < 0:
                if running_qty <= eps:
                    # Pure carry-in exit for shares acquired prior to export window
                    leg = replace(f, position_effect="CLOSE_ORPHAN_CARRY_IN")
                    normalized_fills.append(leg)
                    continue
                if running_qty + delta < -max(eps, running_qty * 1e-6):
                    # Partial carry-in exit: clamp to observed in-window inventory, close cleanly, flag TRUNCATED_START
                    close_qty = running_qty
                    ratio = close_qty / max(f.qty, eps)
                    leg_close = replace(
                        f,
                        qty=close_qty,
                        notional_quote=close_qty * f.price * mult,
                        fee_quote=f.fee_quote * ratio,
                        fee_usd=f.fee_usd * ratio,
                        builder_fee_quote=f.builder_fee_quote * ratio,
                        position_effect="CLOSE",
                    )
                    normalized_fills.append(leg_close)
                    cur_fills.append(leg_close)
                    cur_flags.append("truncated_start_carry_in")
                    exit_qty_sum += close_qty
                    exit_val_sum += close_qty * f.price
                    status = "EXPIRED_WORTHLESS" if (f.event_type == "REDEEM" and f.price <= 1e-6) else "CLOSED"
                    _flush_position(status, f.timestamp_ms)
                    continue

            # Check for atomic Long<->Short flip (margin/perps)
            if book_allow_short and abs(running_qty) > eps and (running_qty * (running_qty + delta) < -eps):
                close_qty = abs(running_qty)
                open_qty = abs(delta) - close_qty
                ratio_close = close_qty / max(f.qty, eps)
                ratio_open = open_qty / max(f.qty, eps)

                leg_close = replace(
                    f,
                    canonical_fill_id=make_canonical_id(f.canonical_fill_id, "flip", 0),
                    parent_fill_id=f.canonical_fill_id,
                    split_leg_index=0,
                    qty=close_qty,
                    notional_quote=close_qty * f.price * mult,
                    fee_quote=f.fee_quote * ratio_close,
                    fee_usd=f.fee_usd * ratio_close,
                    builder_fee_quote=f.builder_fee_quote * ratio_close,
                    position_effect="CLOSE",
                )
                leg_open = replace(
                    f,
                    canonical_fill_id=make_canonical_id(f.canonical_fill_id, "flip", 1),
                    parent_fill_id=f.canonical_fill_id,
                    split_leg_index=1,
                    qty=open_qty,
                    notional_quote=open_qty * f.price * mult,
                    fee_quote=f.fee_quote * ratio_open,
                    fee_usd=f.fee_usd * ratio_open,
                    builder_fee_quote=f.builder_fee_quote * ratio_open,
                    venue_realized_pnl=0.0,
                    position_effect="OPEN",
                )
                normalized_fills.extend([leg_close, leg_open])

                cur_fills.append(leg_close)
                exit_qty_sum += close_qty
                exit_val_sum += close_qty * f.price
                _flush_position("CLOSED", f.timestamp_ms)

                direction = "LONG" if leg_open.side == "BUY" else "SHORT"
                open_ts_ms = f.timestamp_ms
                running_qty = open_qty if direction == "LONG" else -open_qty
                max_abs_qty = abs(running_qty)
                entry_qty_sum = open_qty
                entry_val_sum = open_qty * f.price
                cur_fills = [leg_open]
                continue

            # Normal open / scale-in / scale-out / close
            if abs(running_qty) <= eps:
                direction = "LONG" if delta > 0 else "SHORT"
                open_ts_ms = f.timestamp_ms
                leg = replace(f, position_effect="OPEN")
                normalized_fills.append(leg)
                cur_fills = [leg]
                running_qty = delta
                max_abs_qty = abs(running_qty)
                entry_qty_sum = abs(delta)
                entry_val_sum = abs(delta) * f.price
            elif running_qty * delta > 0:
                leg = replace(f, position_effect="OPEN")
                normalized_fills.append(leg)
                cur_fills.append(leg)
                running_qty += delta
                max_abs_qty = max(max_abs_qty, abs(running_qty))
                entry_qty_sum += abs(delta)
                entry_val_sum += abs(delta) * f.price
            else:
                leg = replace(f, position_effect="CLOSE")
                normalized_fills.append(leg)
                cur_fills.append(leg)
                running_qty += delta
                exit_qty_sum += f.qty
                exit_val_sum += f.qty * f.price
                if abs(running_qty) <= max(eps, entry_qty_sum * 1e-6):
                    if f.event_type == "LIQUIDATION":
                        status = "LIQUIDATED"
                    elif f.event_type == "REDEEM" and f.price <= 1e-6:
                        status = "EXPIRED_WORTHLESS"
                    else:
                        status = "CLOSED"
                    _flush_position(status, f.timestamp_ms)

        if cur_fills:
            if exit_qty_sum > eps:
                cur_flags.append("partially_closed")
                _flush_position("PARTIALLY_CLOSED", None)
            else:
                _flush_position("OPEN", None)

    positions.sort(key=lambda p: (p.open_ts_ms, p.canonical_symbol))

    # Attribute funding/swap cashflows to overlapping round-trips (supports hourly AND daily-rolled intervals!)
    if cashflows:
        for cf in cashflows:
            if cf.event_type not in ("FUNDING", "SWAP") or not cf.canonical_symbol:
                continue
            if cf.interval_end_ts_ms is not None and cf.interval_end_ts_ms > cf.timestamp_ms:
                # Daily-aggregated rollup covering [cf.timestamp_ms, cf.interval_end_ts_ms)
                overlapping: list[tuple[CanonicalPosition, float]] = []
                for p in positions:
                    if p.canonical_symbol != cf.canonical_symbol:
                        continue
                    end_ts = p.close_ts_ms if p.close_ts_ms is not None else cf.interval_end_ts_ms
                    ov_start = max(p.open_ts_ms, cf.timestamp_ms)
                    ov_end = min(end_ts, cf.interval_end_ts_ms)
                    if ov_end >= ov_start and p.open_ts_ms < cf.interval_end_ts_ms and end_ts >= cf.timestamp_ms:
                        w = max(1.0, float(ov_end - ov_start)) * max(p.max_qty, 1e-9)
                        overlapping.append((p, w))
                if overlapping:
                    tot_w = sum(w for _, w in overlapping)
                    for p, w in overlapping:
                        share = w / max(tot_w, 1e-12)
                        p.total_funding_quote += cf.amount_quote * share
                        p.net_pnl_quote = p.gross_pnl_quote - p.total_fees_quote + p.total_funding_quote
                        denom = p.avg_entry_price * p.total_entry_qty
                        if denom > eps:
                            p.return_pct_unlev = p.net_pnl_quote / denom
                    cf.round_trip_id = overlapping[0][0].round_trip_id
            else:
                for p in positions:
                    if p.canonical_symbol != cf.canonical_symbol:
                        continue
                    end_ts = p.close_ts_ms if p.close_ts_ms is not None else 10**18
                    if p.open_ts_ms <= cf.timestamp_ms <= end_ts:
                        p.total_funding_quote += cf.amount_quote
                        p.net_pnl_quote = p.gross_pnl_quote - p.total_fees_quote + p.total_funding_quote
                        denom = p.avg_entry_price * p.total_entry_qty
                        if denom > eps:
                            p.return_pct_unlev = p.net_pnl_quote / denom
                        cf.round_trip_id = p.round_trip_id
                        break

    return normalized_fills, positions


def reconcile_orders_to_positions(
    positions: list[CanonicalPosition],
    orders: list[CanonicalFill],
    pre_open_tolerance_ms: int = 5,
    post_close_tolerance_ms: int = 5,
) -> dict[str, Any]:
    """Attach unlinked order rows (e.g. Binance Copy-Trade export) to parent positions.

    Supports BOTH:
    - Hedge mode (`positionSide in ("LONG", "SHORT")`): matches `(canonical_symbol, direction)`
    - One-Way mode (`positionSide in ("BOTH", "ONE_WAY", "")`): matches `canonical_symbol` across
      BOTH directions inside `[open - tol, close + tol]`, disambiguating boundary overlaps via
      `venue_realized_pnl` and closing/opening side!
    """
    by_key: dict[tuple[str, str], list[CanonicalPosition]] = defaultdict(list)
    by_sym: dict[str, list[CanonicalPosition]] = defaultdict(list)
    for p in positions:
        by_key[(p.canonical_symbol, p.direction)].append(p)
        by_sym[p.canonical_symbol].append(p)
        p.reconciled_fills = []

    for lst in by_key.values():
        lst.sort(key=lambda x: x.open_ts_ms)
    for lst in by_sym.values():
        lst.sort(key=lambda x: x.open_ts_ms)

    linked = 0
    unmatched: list[CanonicalFill] = []
    pre_open_matches = 0

    for o in sorted(orders, key=lambda x: (x.timestamp_ms, x.seq_tiebreaker)):
        pside_up = (o.position_side or "").upper()
        is_hedge = pside_up in ("LONG", "SHORT")
        candidates = by_key.get((o.canonical_symbol, pside_up), []) if is_hedge else by_sym.get(o.canonical_symbol, [])

        matched_pos: CanonicalPosition | None = None
        in_window: list[CanonicalPosition] = []
        for p in candidates:
            end_ts = p.close_ts_ms if p.close_ts_ms is not None else 10**18
            if p.open_ts_ms <= o.timestamp_ms <= end_ts:
                in_window.append(p)

        if len(in_window) == 1:
            matched_pos = in_window[0]
        elif len(in_window) > 1:
            # Boundary overlap between adjacent positions: disambiguate by closing/opening side + realized PnL
            has_rpnl = o.venue_realized_pnl is not None and abs(o.venue_realized_pnl) > 1e-9
            for p in in_window:
                entry_side = "BUY" if p.direction == "LONG" else "SELL"
                if has_rpnl and o.side != entry_side:
                    matched_pos = p
                    break
                if (not has_rpnl) and o.side == entry_side:
                    matched_pos = p
                    break
            if matched_pos is None:
                matched_pos = in_window[0]

        if matched_pos is None:
            # Allow tiny pre-open / post-close ms tolerance (e.g. -1ms/-2ms exchange timestamp skew)
            for p in candidates:
                entry_side = "BUY" if p.direction == "LONG" else "SELL"
                end_ts = p.close_ts_ms if p.close_ts_ms is not None else 10**18
                if o.side == entry_side and (p.open_ts_ms - pre_open_tolerance_ms <= o.timestamp_ms < p.open_ts_ms):
                    matched_pos = p
                    pre_open_matches += 1
                    break
                if o.side != entry_side and (end_ts < o.timestamp_ms <= end_ts + post_close_tolerance_ms):
                    matched_pos = p
                    break

        if matched_pos is not None:
            o.native_position_id = matched_pos.native_position_id or matched_pos.round_trip_id
            entry_side = "BUY" if matched_pos.direction == "LONG" else "SELL"
            o.position_effect = "OPEN" if o.side == entry_side else "CLOSE"
            matched_pos.reconciled_fills.append(o)
            linked += 1
        else:
            unmatched.append(o)

    covered = 0
    full_qty_reconciled = 0
    max_entry_vwap_diff = 0.0
    max_close_vwap_diff = 0.0
    residuals: list[dict[str, Any]] = []

    for p in positions:
        if not p.reconciled_fills:
            p.entry_mode = "UNCOVERED"
            continue
        covered += 1
        p.reconciled_fills.sort(key=lambda x: (x.timestamp_ms, x.seq_tiebreaker))
        e_fills = p.entry_fills
        x_fills = p.exit_fills
        p.entry_order_count = _group_order_count(e_fills)
        p.exit_order_count = _group_order_count(x_fills)
        p.raw_fill_count = len(p.reconciled_fills)
        p.entry_mode = classify_entry_mode(e_fills, p.open_ts_ms)
        if e_fills and e_fills[0].price > 0:
            p.initial_entry_price = e_fills[0].price

        e_qty = sum(f.qty for f in e_fills)
        x_qty = sum(f.qty for f in x_fills)
        ref_qty = max(p.total_exit_qty, p.max_qty, 1e-12)
        e_gap = abs(e_qty - ref_qty)
        x_gap = abs(x_qty - p.total_exit_qty)
        is_still_active = p.status in ("OPEN", "PARTIALLY_CLOSED") or p.close_ts_ms is None
        qty_ok = (e_gap <= max(1e-6, ref_qty * 1e-4)) and (x_gap <= max(1e-6, ref_qty * 1e-4))
        if qty_ok:
            full_qty_reconciled += 1
        elif not is_still_active:
            if "partial_order_reconciliation" not in p.flags:
                p.flags.append("partial_order_reconciliation")
            residuals.append(
                {
                    "round_trip_id": p.round_trip_id,
                    "symbol": p.canonical_symbol,
                    "entry_qty_orders": round(e_qty, 6),
                    "exit_qty_orders": round(x_qty, 6),
                    "reported_closed_qty": round(p.total_exit_qty, 6),
                    "entry_gap": round(ref_qty - e_qty, 6),
                    "exit_gap": round(p.total_exit_qty - x_qty, 6),
                }
            )

        if e_qty > 0 and qty_ok:
            e_vwap = sum(f.qty * f.price for f in e_fills) / e_qty
            max_entry_vwap_diff = max(max_entry_vwap_diff, abs(e_vwap - p.avg_entry_price))
        if x_qty > 0 and p.avg_exit_price is not None:
            x_vwap = sum(f.qty * f.price for f in x_fills) / x_qty
            max_close_vwap_diff = max(max_close_vwap_diff, abs(x_vwap - p.avg_exit_price))

        maker_ntl = sum(
            f.notional_quote
            for f in p.reconciled_fills
            if f.liquidity_role == "MAKER" or (f.order_type == "LIMIT" and (f.placement_lag_sec or 0) > 0)
        )
        tot_ntl = sum(f.notional_quote for f in p.reconciled_fills)
        if tot_ntl > 0:
            p.maker_ratio = maker_ntl / tot_ntl

    return {
        "total_orders": len(orders),
        "linked_orders": linked,
        "unmatched_orders": len(unmatched),
        "pre_open_tolerance_matches": pre_open_matches,
        "total_positions": len(positions),
        "covered_positions": covered,
        "uncovered_positions": len(positions) - covered,
        "fully_reconciled_positions": full_qty_reconciled,
        "max_entry_vwap_diff": max_entry_vwap_diff,
        "max_close_vwap_diff": max_close_vwap_diff,
        "residuals_count": len(residuals),
        "residuals": residuals,
    }


def reconstruct_equity_rollback(
    positions: list[CanonicalPosition],
    cashflows: list[CashflowEvent],
    terminal_balance_usd: float | None = None,
    initial_balance_usd: float | None = None,
) -> list[EquityPoint]:
    """Reconstruct transfer-neutral account equity & TWR curve across transfers, rebates, and closed PnLs.

    Guards:
    - Never clamps `$0` empty perp balance to `$100` (treats `terminal_balance_usd <= 0` as unobserved).
    - Filters non-USD/stablecoin fee deposits (e.g. `BNB` `LEAD_FEE_DEPOSIT`) out of USD equity transfers.
    - Includes protocol income cashflows (`MAKER_REBATE`, `TAKER_REBATE`, `YIELD`, `REWARD`, `FEE_REBATE`)
      in TWR & cumulative PnL.
    """
    # Guard against empty $0 perp marginBalance (e.g. Hyperliquid Unified Account with equity in spot)
    if terminal_balance_usd is not None and terminal_balance_usd <= 0.0:
        terminal_balance_usd = None

    events: list[tuple[int, str, float]] = []
    pos_times: list[int] = []
    for p in positions:
        pos_times.append(p.open_ts_ms)
        if p.close_ts_ms is not None:
            pos_times.append(p.close_ts_ms)
            events.append((p.close_ts_ms, "pnl", p.net_pnl_quote))
    w_start = min(pos_times) if pos_times else 0
    w_end = max(pos_times) if pos_times else 10**18

    # Filter transfers strictly to USD/stablecoin assets (never add raw BNB units to USD equity!)
    usd_transfers_all = [
        cf
        for cf in cashflows
        if cf.event_type in ("DEPOSIT", "WITHDRAWAL")
        and (cf.quote_currency or "USD").upper() in USD_STABLECOINS
        and cf.timestamp_ms <= w_end
    ]
    usd_transfers_win = [cf for cf in usd_transfers_all if cf.timestamp_ms >= w_start]

    # Check if full-history ledger transfers explain terminal_balance cleanly (e.g. Hyperliquid unified ledger)
    use_full_transfers = False
    if terminal_balance_usd is not None and usd_transfers_all:
        pnl_sum = sum(v for _, _, v in events)
        tr_all_sum = sum(cf.amount_quote for cf in usd_transfers_all)
        inferred_init_all = terminal_balance_usd - (pnl_sum + tr_all_sum)
        # If full deposits + PnL reconcile near zero starting equity (wallet funded via observed deposits)
        if -max(500.0, terminal_balance_usd * 0.10) <= inferred_init_all <= max(5000.0, terminal_balance_usd * 0.50):
            if len(usd_transfers_all) > len(usd_transfers_win):
                use_full_transfers = True

    active_transfers = usd_transfers_all if use_full_transfers else usd_transfers_win
    for cf in active_transfers:
        events.append((cf.timestamp_ms, "transfer", cf.amount_quote))

    # Include protocol income cashflows (rebates, yield, rewards) inside window
    for cf in cashflows:
        if cf.event_type in PROTOCOL_INCOME_TYPES and w_start <= cf.timestamp_ms <= w_end:
            events.append((cf.timestamp_ms, "pnl", cf.amount_quote))

    events.sort(key=lambda x: (x[0], 0 if x[1] == "transfer" else 1))

    if use_full_transfers and terminal_balance_usd is not None:
        total_delta = sum(v for _, _, v in events)
        start_eq = max(0.0, terminal_balance_usd - total_delta)
    elif terminal_balance_usd is not None:
        total_delta = sum(v for _, _, v in events)
        start_eq = max(terminal_balance_usd * 0.25, terminal_balance_usd - total_delta, 100.0)
    elif initial_balance_usd is not None:
        start_eq = initial_balance_usd
    else:
        pre_dep = sum(cf.amount_quote for cf in usd_transfers_all if cf.timestamp_ms <= w_start)
        peak_ntl = max((p.peak_notional_usd for p in positions), default=5000.0)
        # Guard unobserved-balance ledgers against artificial -100% bankruptcy during normal drawdowns
        cum_run = 0.0
        peak_run = 0.0
        max_dip = 0.0
        min_cum = 0.0
        for _, et, v in events:
            if et == "pnl":
                cum_run += v
                if cum_run > peak_run:
                    peak_run = cum_run
                if peak_run - cum_run > max_dip:
                    max_dip = peak_run - cum_run
                if cum_run < min_cum:
                    min_cum = cum_run
        if pre_dep > 100.0:
            start_eq = max(pre_dep, abs(min_cum) * 1.25)
        else:
            start_eq = max(10000.0, peak_ntl, abs(min_cum) * 1.5, max_dip * 2.0)

    eq = start_eq
    cum_pnl = 0.0
    twr = 1.0
    curve: list[EquityPoint] = []
    if events:
        init_disp_eq = eq if eq > 0 else max(100.0, terminal_balance_usd or 10000.0)
        curve.append(
            EquityPoint(timestamp_ms=events[0][0] - 1, equity_usd=init_disp_eq, cum_pnl_usd=0.0, roi_pct=0.0, twr_index=1.0)
        )

    for ts, etype, val in events:
        eq_before = max(eq, 100.0)
        eq = max(100.0, eq + val) if not (use_full_transfers and etype == "transfer" and eq + val >= 0.0) else (eq + val)
        if etype == "pnl":
            cum_pnl += val
            twr = max(1e-6, twr * (1.0 + val / eq_before))
        curve.append(
            EquityPoint(
                timestamp_ms=ts,
                equity_usd=max(100.0, eq),
                cum_pnl_usd=cum_pnl,
                roi_pct=(twr - 1.0) * 100.0,
                twr_index=twr,
            )
        )

    # Backfill equity_at_open for every position
    if curve:
        for p in positions:
            eq_val = start_eq if start_eq > 100.0 else (curve[0].equity_usd or 10000.0)
            for pt in curve:
                if pt.timestamp_ms <= p.open_ts_ms and pt.equity_usd is not None:
                    eq_val = pt.equity_usd
                elif pt.timestamp_ms > p.open_ts_ms:
                    break
            p.equity_at_open = max(1.0, eq_val)

    return curve
