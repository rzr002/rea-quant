"""Polymarket Data API v2 fetcher & local ledger loader (v1 retired -> 410 Gone as of Dec 2026)."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from rea_quant.ingest.reconstruct import (
    PROTOCOL_INCOME_TYPES,
    reconstruct_equity_rollback,
    reconstruct_round_trips_from_fills,
)
from rea_quant.schema import (
    CashflowEvent,
    CanonicalFill,
    LedgerBundle,
    compute_path_sha256,
    make_canonical_id,
)

POLY_DATA_V2 = "https://data-api.polymarket.com/v2"
POLY_GAMMA = "https://gamma-api.polymarket.com"
CASHFLOW_TYPES = PROTOCOL_INCOME_TYPES | frozenset({"DEPOSIT", "WITHDRAWAL"})


def _get_json(url: str, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "rea-quant/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_polymarket_wallet(
    proxy_wallet: str,
    out_dir: str | Path,
    max_pages: int = 30,
    sleep_sec: float = 0.2,
) -> Path:
    """Fetch canonical activity & chronologically sorted open/redeemable/closed positions from Polymarket v2.

    CRITICAL API quirks enforced:
    - Uses `/v2/activity` (cursor-only) as canonical ledger rather than `/v2/trades`.
    - Passes `sort_by=TIMESTAMP&sort_direction=DESC` on `/v2/positions?status=CLOSED`
      (without it, Polymarket v2 defaults to `REALIZED_PNL DESC`, causing 100% winner survivorship bias!).
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    activity: list[dict[str, Any]] = []
    cursor: str | None = None
    activity_truncated = False
    for page in range(max_pages):
        params: dict[str, Any] = {"user": proxy_wallet, "limit": 1000}
        if cursor:
            params["cursor"] = cursor
        url = f"{POLY_DATA_V2}/activity?{urllib.parse.urlencode(params)}"
        resp = _get_json(url)
        rows = resp.get("data") or []
        activity.extend(rows)
        pag = resp.get("pagination") or {}
        if not pag.get("has_more") or not pag.get("next_cursor"):
            break
        if page == max_pages - 1:
            activity_truncated = True
        cursor = str(pag["next_cursor"])
        time.sleep(sleep_sec)

    (out / "poly_activity.json").write_text(json.dumps(activity, indent=2), encoding="utf-8")

    # Fetch OPEN, REDEEMABLE, and chronologically sorted CLOSED positions as symmetric reconciliation checksums
    pos_seen: dict[tuple[str, str], dict[str, Any]] = {}
    pos_closed_truncated = False
    for status in ("OPEN", "REDEEMABLE", "CLOSED"):
        cursor = None
        for page in range(10):
            params = {"user": proxy_wallet, "status": status, "limit": 1000}
            if status == "CLOSED":
                params["sort_by"] = "TIMESTAMP"
                params["sort_direction"] = "DESC"
            if cursor:
                params["cursor"] = cursor
            try:
                resp = _get_json(f"{POLY_DATA_V2}/positions?{urllib.parse.urlencode(params)}")
            except Exception:
                break
            rows = resp.get("data") or []
            for r in rows:
                tid = str(r.get("token_id") or "")
                st_r = str(r.get("status") or status).upper()
                pos_seen[(tid, st_r)] = r
            pag = resp.get("pagination") or {}
            if not pag.get("has_more") or not pag.get("next_cursor"):
                break
            if status == "CLOSED" and page == 9:
                pos_closed_truncated = True
            cursor = str(pag["next_cursor"])
            time.sleep(sleep_sec)

    pos_all = list(pos_seen.values())
    (out / "poly_positions.json").write_text(json.dumps(pos_all, indent=2), encoding="utf-8")
    (out / "poly_meta.json").write_text(
        json.dumps(
            {
                "venue": "polymarket",
                "proxy_wallet": proxy_wallet,
                "fetched_at_ms": int(time.time() * 1000),
                "activity_count": len(activity),
                "activity_truncated": activity_truncated,
                "positions_count": len(pos_all),
                "positions_sort_by": "TIMESTAMP",
                "positions_closed_truncated": pos_closed_truncated,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def load_polymarket_dir(data_dir: str | Path, name: str | None = None) -> LedgerBundle:
    """Load local Polymarket Data API v2 JSON files with CTF paired-collateral & unredeemed settlement."""
    root = Path(data_dir)
    meta = json.loads((root / "poly_meta.json").read_text(encoding="utf-8")) if (root / "poly_meta.json").exists() else {}
    wallet = str(meta.get("proxy_wallet") or root.name)
    slug = name or f"poly-{wallet[:8]}"

    raw_pos_summary: list[dict[str, Any]] = []
    if (root / "poly_positions.json").exists():
        raw_pos_summary = json.loads((root / "poly_positions.json").read_text(encoding="utf-8"))

    # Also support optional unbiased timestamp audit checksum file if present alongside poly_positions.json
    pos_by_token: dict[str, dict[str, Any]] = {}
    cond_outcomes: dict[str, dict[str, tuple[str, str, str, str]]] = defaultdict(dict)
    for prow in raw_pos_summary:
        tid = str(prow.get("token_id") or "")
        cid = str(prow.get("condition_id") or "")
        if tid:
            # Prefer REDEEMABLE / CLOSED over stale OPEN if duplicated
            if tid not in pos_by_token or str(prow.get("status") or "").upper() in ("REDEEMABLE", "CLOSED"):
                pos_by_token[tid] = prow
        if cid and tid:
            mslug = str(prow.get("slug") or cid)
            eslug = str(prow.get("event_slug") or mslug)
            out_lbl = str(prow.get("outcome") or prow.get("outcome_index") or "")
            cond_outcomes[cid][tid] = (tid, out_lbl, mslug, eslug)
            opp_tid = str(prow.get("opposite_token_id") or "")
            opp_lbl = str(prow.get("opposite_outcome") or "")
            if opp_tid and opp_tid not in cond_outcomes[cid]:
                cond_outcomes[cid][opp_tid] = (opp_tid, opp_lbl or "Opp", mslug, eslug)

    raw_act = json.loads((root / "poly_activity.json").read_text(encoding="utf-8"))

    # Pre-scan which condition_ids have directional TRADE events & record their observed outcome tokens
    traded_conds: set[str] = set()
    traded_cond_tokens: dict[str, dict[str, tuple[str, str, str, str]]] = defaultdict(dict)
    trade_timestamps_ms: list[int] = []
    for item in raw_act:
        ev = str(item.get("type") or "TRADE").upper()
        if ev == "TRADE":
            cid = str(item.get("condition_id") or "")
            tid = str(item.get("token_id") or "")
            ts_sec = int(item.get("timestamp") or 0)
            ts_ms = ts_sec * 1000 if ts_sec < 10**12 else ts_sec
            trade_timestamps_ms.append(ts_ms)
            if cid:
                traded_conds.add(cid)
                if tid:
                    mslug = str(item.get("slug") or cid)
                    eslug = str(item.get("event_slug") or mslug)
                    out_lbl = str(item.get("outcome") or item.get("outcome_index") or "")
                    traded_cond_tokens[cid][tid] = (tid, out_lbl, mslug, eslug)

    trade_timestamps_ms.sort()

    fills: list[CanonicalFill] = []
    cashflows: list[CashflowEvent] = []
    treasury_events: list[dict[str, Any]] = []
    in_window_buy_qty_by_token: dict[str, float] = defaultdict(float)

    for idx, item in enumerate(raw_act):
        ev_type = str(item.get("type") or "TRADE").upper()
        ts_sec = int(item.get("timestamp") or 0)
        ts_ms = ts_sec * 1000 if ts_sec < 10**12 else ts_sec
        token_id = str(item.get("token_id") or "")
        cond_id = str(item.get("condition_id") or "")
        outcome_idx = item.get("outcome_index")
        slug_mkt = str(item.get("slug") or cond_id or token_id)
        event_slug = str(item.get("event_slug") or slug_mkt)
        outcome_label = str(item.get("outcome") or "")
        sym = f"{slug_mkt}:{outcome_label or outcome_idx}"
        size = float(item.get("size") or 0.0)
        price = float(item.get("price") or 0.0)
        usdc_size = float(item.get("usdc_size") or (size * price))

        # 1. Route ALL protocol cashflows (MAKER_REBATE, TAKER_REBATE, YIELD, REWARD, etc.) to CashflowEvent!
        if ev_type in CASHFLOW_TYPES or (not token_id and not cond_id and ev_type not in ("SPLIT", "MERGE", "CONVERT")):
            signed_amt = -abs(usdc_size) if ev_type == "WITHDRAWAL" else abs(usdc_size)
            cashflows.append(
                CashflowEvent(
                    cashflow_id=make_canonical_id("polymarket", wallet, ev_type, ts_ms, signed_amt, idx),
                    venue="polymarket",
                    account_id=wallet,
                    event_type=ev_type,
                    timestamp_ms=ts_ms,
                    amount_quote=signed_amt,
                    quote_currency="USDC",
                    canonical_symbol=None,
                    raw_payload=item,
                )
            )
            continue

        # 2. Zero-fee CTF Paired Collateral Handling (`SPLIT`, `MERGE`, `CONVERT`)
        if ev_type in ("SPLIT", "MERGE", "CONVERT"):
            if cond_id and cond_id not in traded_conds:
                # Pure Delta-Neutral Yield Treasury sleeve ($0 price PnL, $0 fee) — never pollute directional trades!
                treasury_events.append(
                    {
                        "event_type": ev_type,
                        "timestamp_ms": ts_ms,
                        "condition_id": cond_id,
                        "slug": slug_mkt,
                        "size": size,
                        "usdc_size": usdc_size,
                    }
                )
                continue

            # Paired directional SPLIT/MERGE on a condition with active TRADE legs: expand zero-fee legs @ $0.50
            pair_tokens = list(traded_cond_tokens.get(cond_id, {}).values())
            if len(pair_tokens) < 2:
                pair_tokens = list(cond_outcomes.get(cond_id, {}).values())[:2]
            if len(pair_tokens) >= 2 and size > 0:
                leg_side = "BUY" if ev_type == "SPLIT" else "SELL"
                for leg_i, (ltid, llbl, lslug, leslug) in enumerate(pair_tokens[:2]):
                    lsym = f"{lslug}:{llbl}"
                    fills.append(
                        CanonicalFill(
                            canonical_fill_id=make_canonical_id(
                                "polymarket", wallet, item.get("transaction_hash"), ltid, ev_type, ts_ms, idx, leg_i
                            ),
                            venue="polymarket",
                            account_id=wallet,
                            asset_class="prediction",
                            raw_symbol=ltid,
                            canonical_symbol=lsym,
                            market_group_id=leslug,
                            outcome_label=llbl,
                            event_type=ev_type,
                            side=leg_side,
                            timestamp_ms=ts_ms,
                            qty=size,
                            price=0.5,
                            notional_quote=size * 0.5,
                            quote_currency="USDC",
                            fee_quote=0.0,
                            fee_usd=0.0,
                            liquidity_role="PROTOCOL",
                            tx_hash=item.get("transaction_hash"),
                            seq_tiebreaker=idx * 2 + leg_i,
                            ingestion_source="polymarket_v2_activity",
                            raw_payload=item,
                        )
                    )
                    if leg_side == "BUY":
                        in_window_buy_qty_by_token[ltid] += size
                continue
            # Fallback if complementary outcomes unresolvable: record as treasury event rather than fake `:999` loss
            treasury_events.append(
                {
                    "event_type": ev_type,
                    "timestamp_ms": ts_ms,
                    "condition_id": cond_id,
                    "slug": slug_mkt,
                    "size": size,
                    "usdc_size": usdc_size,
                }
            )
            continue

        # 3. Standard directional TRADE / REDEEM fills
        side = str(item.get("side") or ("SELL" if ev_type == "REDEEM" else "BUY")).upper()
        if ev_type == "REDEEM":
            if price <= 0 and size > 0 and usdc_size > 0:
                price = usdc_size / size
            implied_fee = 0.0
            role = "PROTOCOL"
        else:
            implied_fee = (
                max(0.0, usdc_size - size * price)
                if side == "BUY"
                else max(0.0, size * price - usdc_size)
            )
            role = "TAKER" if implied_fee > 1e-6 else "MAKER"

        if side == "BUY" and token_id:
            in_window_buy_qty_by_token[token_id] += size

        fills.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id(
                    "polymarket", wallet, item.get("transaction_hash"), token_id, ev_type, ts_ms, idx
                ),
                venue="polymarket",
                account_id=wallet,
                asset_class="prediction",
                raw_symbol=token_id,
                canonical_symbol=sym,
                market_group_id=event_slug,
                outcome_label=outcome_label,
                event_type=ev_type,
                side=side,
                timestamp_ms=ts_ms,
                qty=size,
                price=price,
                notional_quote=size * price,
                quote_currency="USDC",
                fee_quote=implied_fee,
                fee_usd=implied_fee,
                liquidity_role=role,
                tx_hash=item.get("transaction_hash"),
                seq_tiebreaker=idx * 2,
                ingestion_source="polymarket_v2_activity",
                raw_payload=item,
            )
        )

    # Long-only ERC-1155 inventory reconstruction (never flip-split into phantom SHORT!)
    norm_fills, positions = reconstruct_round_trips_from_fills(fills, cashflows, allow_short=False)

    # 4. Settle unredeemed expired losers & resolved unredeemed winners from `poly_positions.json`
    unredeemed_losers_settled = 0
    resolved_winners_settled = 0
    for p in positions:
        if p.status not in ("OPEN", "PARTIALLY_CLOSED") or not p.raw_symbol:
            continue
        prow = pos_by_token.get(p.raw_symbol)
        if not prow:
            continue
        st = str(prow.get("status") or "").upper()
        cur_px = float(prow.get("current_price") or 0.0)
        redeemable = bool(prow.get("redeemable"))
        if not (st in ("REDEEMABLE", "CLOSED") or redeemable):
            continue
        last_ev_sec = int(prow.get("last_event_at") or 0)
        settle_ts = max(p.open_ts_ms + 60_000, last_ev_sec * 1000 if last_ev_sec > 0 else p.open_ts_ms + 3_600_000)
        rem_qty = max(0.0, p.total_entry_qty - p.total_exit_qty)
        if rem_qty <= 1e-9:
            continue

        if cur_px <= 0.001:
            # Expired worthless at $0.00!
            p.total_exit_qty += rem_qty
            tot_exit_val = sum(f.qty * f.price for f in p.exit_fills)
            p.avg_exit_price = tot_exit_val / max(p.total_exit_qty, 1e-12)
            p.gross_pnl_quote = (p.avg_exit_price - p.avg_entry_price) * p.total_entry_qty
            p.net_pnl_quote = p.gross_pnl_quote - p.total_fees_quote + p.total_funding_quote
            denom = p.avg_entry_price * p.total_entry_qty
            p.return_pct_unlev = (p.net_pnl_quote / denom) if denom > 1e-12 else -1.0
            p.status = "EXPIRED_WORTHLESS"
            p.close_ts_ms = settle_ts
            p.hold_duration_sec = (settle_ts - p.open_ts_ms) / 1000.0
            if "unredeemed_expired_loser" not in p.flags:
                p.flags.append("unredeemed_expired_loser")
            unredeemed_losers_settled += 1
        elif cur_px >= 0.999 and redeemable:
            # Resolved winner awaiting on-chain redeem at $1.00
            p.total_exit_qty += rem_qty
            tot_exit_val = sum(f.qty * f.price for f in p.exit_fills) + rem_qty * 1.0
            p.avg_exit_price = tot_exit_val / max(p.total_exit_qty, 1e-12)
            p.gross_pnl_quote = (p.avg_exit_price - p.avg_entry_price) * p.total_entry_qty
            p.net_pnl_quote = p.gross_pnl_quote - p.total_fees_quote + p.total_funding_quote
            denom = p.avg_entry_price * p.total_entry_qty
            p.return_pct_unlev = (p.net_pnl_quote / denom) if denom > 1e-12 else 0.0
            p.status = "CLOSED"
            p.close_ts_ms = settle_ts
            p.hold_duration_sec = (settle_ts - p.open_ts_ms) / 1000.0
            if "resolved_unredeemed_winner" not in p.flags:
                p.flags.append("resolved_unredeemed_winner")
            resolved_winners_settled += 1

    # 5. Compute automated treasury MERGE -> TRADE latency statistics
    merge_to_trade_sec: list[float] = []
    if treasury_events and trade_timestamps_ms:
        t_arr = np.array(trade_timestamps_ms, dtype=np.int64)
        for te in treasury_events:
            if te["event_type"] == "MERGE":
                ts = int(te["timestamp_ms"])
                idx_next = int(np.searchsorted(t_arr, ts, side="left"))
                if idx_next < len(t_arr):
                    dt = (int(t_arr[idx_next]) - ts) / 1000.0
                    if 0.0 <= dt <= 86_400.0:
                        merge_to_trade_sec.append(dt)

    # 6. Ground-truth v2 reconciliation checksum on pure in-window tokens
    chk_n = 0
    chk_recon_pnl = 0.0
    chk_v2_pnl = 0.0
    pos_pnl_by_token: dict[str, float] = defaultdict(float)
    for p in positions:
        if p.raw_symbol and p.status in ("CLOSED", "EXPIRED_WORTHLESS", "LIQUIDATED"):
            pos_pnl_by_token[p.raw_symbol] += p.net_pnl_quote

    for tid, recon_pnl in pos_pnl_by_token.items():
        prow = pos_by_token.get(tid)
        if not prow:
            continue
        v2_tot_sz = float(prow.get("total_size") or 0.0)
        in_win_buy = in_window_buy_qty_by_token.get(tid, 0.0)
        if v2_tot_sz > 0 and in_win_buy > 0 and v2_tot_sz <= in_win_buy * 1.005:
            chk_n += 1
            chk_recon_pnl += recon_pnl
            chk_v2_pnl += float(prow.get("total_pnl") or 0.0)

    carry_clamped = sum(1 for p in positions if "truncated_start_carry_in" in p.flags)
    orphan_carry_exits = sum(1 for f in norm_fills if f.position_effect == "CLOSE_ORPHAN_CARRY_IN")

    equity_curve = reconstruct_equity_rollback(positions, cashflows)

    reconcile_summary = {
        "status": "reconstructed_from_fills",
        "unredeemed_losers_settled_count": unredeemed_losers_settled,
        "resolved_winners_settled_count": resolved_winners_settled,
        "carry_in_clamped_count": carry_clamped,
        "carry_in_orphan_exits_skipped": orphan_carry_exits,
        "treasury_split_merge_count": len(treasury_events),
        "treasury_merge_to_trade_median_sec": round(float(np.median(merge_to_trade_sec)), 2) if merge_to_trade_sec else None,
        "treasury_merge_to_trade_n": len(merge_to_trade_sec),
        "v2_checksum_n": chk_n,
        "v2_checksum_recon_pnl_usd": round(chk_recon_pnl, 2),
        "v2_checksum_expected_pnl_usd": round(chk_v2_pnl, 2),
        "v2_checksum_diff_usd": round(chk_recon_pnl - chk_v2_pnl, 2) if chk_n > 0 else None,
        "residuals_count": 0,
        "residuals": [],
    }

    return LedgerBundle(
        name=slug,
        venue="polymarket",
        account_id=wallet,
        source_path=str(root),
        source_sha256=compute_path_sha256(str(root)),
        fills=norm_fills,
        positions=positions,
        cashflows=cashflows,
        equity_curve=equity_curve,
        metadata={
            "v2_positions_checksum_count": len(raw_pos_summary),
            "activity_truncated": bool(meta.get("activity_truncated")),
            "positions_closed_truncated": bool(meta.get("positions_closed_truncated")),
            "treasury_events_count": len(treasury_events),
            "treasury_merge_to_trade_median_sec": reconcile_summary["treasury_merge_to_trade_median_sec"],
            "treasury_merge_to_trade_n": len(merge_to_trade_sec),
            "reconcile_summary": reconcile_summary,
        },
    )
