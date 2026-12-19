"""Hyperliquid free public Info API fetcher & local JSON ledger loader."""

from __future__ import annotations

import json
import time
import urllib.request
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from rea_quant.ingest.reconstruct import (
    USD_STABLECOINS,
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

HL_INFO_URL = "https://api.hyperliquid.xyz/info"


def _hl_post(payload: dict[str, Any], timeout: int = 20) -> Any:
    req = urllib.request.Request(
        HL_INFO_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "rea-quant/0.2"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _hl_signed_net_delta(item: dict[str, Any]) -> Decimal:
    """Compute exact signed inventory delta for a Hyperliquid fill (accounting for spot base-asset fees)."""
    raw_coin = str(item.get("coin") or "")
    side_b = str(item.get("side") or "").upper() == "B"
    sz = Decimal(str(item.get("sz") or "0"))
    fee = Decimal(str(item.get("fee") or "0"))
    fee_tok = str(item.get("feeToken") or "USDC").upper()
    if side_b:
        if raw_coin.startswith("@") and fee_tok not in USD_STABLECOINS:
            return sz - fee
        return sz
    return -sz


def _chain_hl_fills_by_start_position(raw_fills: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Order Hyperliquid fills per coin chronologically using `startPosition` chaining within equal timestamps.

    Hyperliquid `tid` is a random non-monotonic 50-bit ID; sorting by `(time, tid)` causes ~80%+
    intra-ms `startPosition` discontinuities. Chaining `next.startPosition == prev.startPosition + delta`
    restores exact execution sequence.
    """
    by_coin: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in raw_fills:
        by_coin[str(item.get("coin") or "")].append(item)

    ordered_all: list[dict[str, Any]] = []
    discontinuities = 0
    tol = Decimal("1e-4")

    for _coin, items in by_coin.items():
        by_time: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_time[int(it.get("time") or 0)].append(it)

        prev_end: Decimal | None = None
        for t_ms in sorted(by_time.keys()):
            bucket = by_time[t_ms]
            if len(bucket) == 1:
                it = bucket[0]
                sp_raw = it.get("startPosition")
                if sp_raw is not None:
                    sp = Decimal(str(sp_raw))
                    if prev_end is not None and abs(sp - prev_end) > tol:
                        discontinuities += 1
                    prev_end = sp + _hl_signed_net_delta(it)
                ordered_all.append(it)
                continue

            # Check if startPosition is available on bucket items
            has_sp = all(it.get("startPosition") is not None for it in bucket)
            if not has_sp:
                bucket_sorted = sorted(bucket, key=lambda x: int(x.get("tid") or 0))
                ordered_all.extend(bucket_sorted)
                continue

            remaining = list(range(len(bucket)))
            sps = [Decimal(str(it["startPosition"])) for it in bucket]
            ends = [sps[i] + _hl_signed_net_delta(bucket[i]) for i in range(len(bucket))]

            # Pick starting node of this ms bucket:
            # 1) matches `prev_end` from prior timestamp, else
            # 2) has no predecessor inside the bucket (its startPosition doesn't match any other item's end), else
            # 3) smallest abs(startPosition)
            chained_idx: list[int] = []
            cur_target = prev_end

            while remaining:
                chosen = None
                if cur_target is not None:
                    best_diff = None
                    for i in remaining:
                        d = abs(sps[i] - cur_target)
                        if d <= tol and (best_diff is None or d < best_diff):
                            best_diff = d
                            chosen = i
                if chosen is None:
                    if cur_target is not None:
                        discontinuities += 1
                    # Find a root node whose startPosition is not another remaining node's end
                    rem_ends = [ends[j] for j in remaining]
                    roots = [
                        i
                        for i in remaining
                        if not any(abs(sps[i] - e) <= tol for j, e in zip(remaining, rem_ends) if j != i)
                    ]
                    pool = roots if roots else remaining
                    chosen = min(pool, key=lambda i: (abs(sps[i]), int(bucket[i].get("tid") or 0)))

                chained_idx.append(chosen)
                remaining.remove(chosen)
                cur_target = ends[chosen]

            prev_end = cur_target
            for i in chained_idx:
                ordered_all.append(bucket[i])

    # Preserve global chronological timestamp order while keeping chained per-coin order within each ms
    # Assign a stable index per item
    indexed = list(enumerate(ordered_all))
    indexed.sort(key=lambda pair: (int(pair[1].get("time") or 0), pair[0]))
    return [pair[1] for pair in indexed], discontinuities


def fetch_hyperliquid_wallet(
    address: str,
    out_dir: str | Path,
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    max_fills: int = 10000,
    sleep_sec: float = 0.25,
) -> Path:
    """Fetch public fills, funding, unified spot+perp states, HIP-3 states, and non-funding ledger updates."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    now_ms = end_time_ms or int(time.time() * 1000)
    orig_start = start_time_ms or (now_ms - 180 * 86400 * 1000)
    cur_start = orig_start

    fills_by_tid: dict[Any, dict[str, Any]] = {}
    truncated = False
    for _ in range(10):
        resp = _hl_post(
            {
                "type": "userFillsByTime",
                "user": address,
                "startTime": cur_start,
                "endTime": now_ms,
                "aggregateByTime": False,
            }
        )
        if not isinstance(resp, list) or not resp:
            break
        prev_len = len(fills_by_tid)
        max_t = cur_start
        for item in resp:
            tid = item.get("tid") or (item.get("hash"), item.get("time"), item.get("coin"), item.get("sz"))
            fills_by_tid[tid] = item
            if int(item.get("time", 0)) > max_t:
                max_t = int(item["time"])
        if len(fills_by_tid) >= max_fills:
            truncated = True
            break
        if len(resp) < 2000 or len(fills_by_tid) == prev_len:
            break
        cur_start = max_t
        time.sleep(sleep_sec)

    fills_list, _ = _chain_hl_fills_by_start_position(list(fills_by_tid.values()))
    (out / "hl_fills.json").write_text(json.dumps(fills_list, indent=2), encoding="utf-8")

    # Funding history
    funding_seen: dict[tuple[str, int], dict[str, Any]] = {}
    f_start = start_time_ms or (int(fills_list[0]["time"]) if fills_list else now_ms - 90 * 86400 * 1000)
    for _ in range(20):
        f_resp = _hl_post(
            {"type": "userFunding", "user": address, "startTime": f_start, "endTime": now_ms}
        )
        if not isinstance(f_resp, list) or not f_resp:
            break
        last_t = f_start
        for item in f_resp:
            t = int(item.get("time", 0))
            coin = str((item.get("delta") or {}).get("coin") or "")
            funding_seen[(coin, t)] = item
            if t > last_t:
                last_t = t
        if len(f_resp) < 500 or last_t <= f_start:
            break
        f_start = last_t + 1
        time.sleep(sleep_sec)

    funding_list = sorted(funding_seen.values(), key=lambda x: int(x.get("time", 0)))
    (out / "hl_funding.json").write_text(json.dumps(funding_list, indent=2), encoding="utf-8")

    # Main perp clearinghouse state
    state = _hl_post({"type": "clearinghouseState", "user": address})
    (out / "hl_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    # Unified account: spot state, portfolio history, spotMeta
    for fname, payload in (
        ("hl_spot_state.json", {"type": "spotClearinghouseState", "user": address}),
        ("hl_portfolio.json", {"type": "portfolio", "user": address}),
        ("hl_spot_meta.json", {"type": "spotMeta"}),
    ):
        try:
            res = _hl_post(payload)
            (out / fname).write_text(json.dumps(res, indent=2), encoding="utf-8")
            time.sleep(sleep_sec)
        except Exception:
            pass

    # Paginated non-funding ledger updates starting from immutable orig_start (never mutated fill cursor! `M-02`)
    try:
        ledger_seen: dict[tuple[Any, ...], dict[str, Any]] = {}
        l_start = max(0, orig_start - 180 * 86400 * 1000)
        for _ in range(20):
            l_resp = _hl_post(
                {
                    "type": "userNonFundingLedgerUpdates",
                    "user": address,
                    "startTime": l_start,
                    "endTime": now_ms,
                }
            )
            if not isinstance(l_resp, list) or not l_resp:
                break
            prev_n = len(ledger_seen)
            last_t = l_start
            for item in l_resp:
                t_val = int(item.get("time") or 0)
                delta = item.get("delta") or {}
                k = (
                    t_val,
                    item.get("hash"),
                    delta.get("type"),
                    delta.get("usdc"),
                    delta.get("netWithdrawnUsd"),
                    delta.get("requestedUsd"),
                    delta.get("vault"),
                )
                ledger_seen[k] = item
                if t_val > last_t:
                    last_t = t_val
            if len(l_resp) < 500 or len(ledger_seen) == prev_n or last_t <= l_start:
                break
            l_start = last_t + 1
            time.sleep(sleep_sec)
        ledger_list = sorted(ledger_seen.values(), key=lambda x: int(x.get("time") or 0))
        (out / "hl_ledger_updates.json").write_text(json.dumps(ledger_list, indent=2), encoding="utf-8")
    except Exception:
        pass

    # Detect any HIP-3 dex prefixes (e.g. `xyz:EWY` -> dex `"xyz"`)
    dexes = sorted({str(it.get("coin") or "").split(":")[0] for it in fills_list if ":" in str(it.get("coin") or "")})
    for dex in dexes:
        try:
            dst = _hl_post({"type": "clearinghouseState", "user": address, "dex": dex})
            (out / f"hl_dex_{dex}_state.json").write_text(json.dumps(dst, indent=2), encoding="utf-8")
            time.sleep(sleep_sec)
        except Exception:
            pass

    (out / "hl_meta.json").write_text(
        json.dumps(
            {
                "venue": "hyperliquid",
                "address": address,
                "fetched_at_ms": int(time.time() * 1000),
                "history_truncated": truncated,
                "hip3_dexes": dexes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def _extract_hl_unified_terminal_balance(root: Path) -> float | None:
    """Compute unified Hyperliquid terminal equity across perp, HIP-3 dex, spot USDC, and portfolio fallback."""
    total = 0.0
    found_any = False

    # 1. Main perp state
    if (root / "hl_state.json").exists():
        try:
            st = json.loads((root / "hl_state.json").read_text(encoding="utf-8"))
            av = (st.get("marginSummary") or {}).get("accountValue")
            if av is not None:
                v = float(Decimal(str(av)))
                total += v
                found_any = True
        except Exception:
            pass

    # 2. HIP-3 dex states
    for dex_file in sorted(root.glob("hl_dex_*_state.json")):
        try:
            st = json.loads(dex_file.read_text(encoding="utf-8"))
            av = (st.get("marginSummary") or {}).get("accountValue")
            if av is not None:
                total += float(Decimal(str(av)))
                found_any = True
        except Exception:
            pass

    # 3. Spot clearinghouse USDC/stablecoin balances (Unified Account collateral!)
    if (root / "hl_spot_state.json").exists():
        try:
            sp = json.loads((root / "hl_spot_state.json").read_text(encoding="utf-8"))
            for bal in sp.get("balances") or []:
                coin = str(bal.get("coin") or "").upper()
                if coin in USD_STABLECOINS:
                    total += float(Decimal(str(bal.get("total") or "0")))
                    found_any = True
        except Exception:
            pass

    if found_any and total > 0.0:
        return total

    # 4. Portfolio allTime history fallback
    if (root / "hl_portfolio.json").exists():
        try:
            pf = json.loads((root / "hl_portfolio.json").read_text(encoding="utf-8"))
            if isinstance(pf, list):
                for entry in pf:
                    if isinstance(entry, list) and len(entry) == 2 and entry[0] == "allTime":
                        hist = (entry[1] or {}).get("accountValueHistory") or []
                        if hist:
                            v = float(Decimal(str(hist[-1][1])))
                            if v > 0.0:
                                return v
        except Exception:
            pass

    return total if (found_any and total > 0.0) else None


def load_hyperliquid_dir(data_dir: str | Path, name: str | None = None) -> LedgerBundle:
    """Load local Hyperliquid JSON files (`hl_fills.json`, `hl_funding.json`, `hl_state.json`, optional unified files)."""
    root = Path(data_dir)
    meta = json.loads((root / "hl_meta.json").read_text(encoding="utf-8")) if (root / "hl_meta.json").exists() else {}
    address = str(meta.get("address") or root.name)
    slug = name or f"hl-{address[:8]}"

    raw_fills = json.loads((root / "hl_fills.json").read_text(encoding="utf-8"))
    chained_fills, sp_discontinuities = _chain_hl_fills_by_start_position(raw_fills)

    fills: list[CanonicalFill] = []
    for idx, item in enumerate(chained_fills):
        raw_coin = str(item.get("coin") or "")
        coin_up = raw_coin.upper()
        side = "BUY" if str(item.get("side") or "").upper() == "B" else "SELL"
        px = float(Decimal(str(item.get("px") or "0")))
        sz = float(Decimal(str(item.get("sz") or "0")))
        # CRITICAL: Hyperliquid `fee` already includes `builderFee` — never subtract both!
        fee_raw = float(Decimal(str(item.get("fee") or "0")))
        fee_token = str(item.get("feeToken") or "USDC").upper()
        builder_fee = float(Decimal(str(item.get("builderFee") or "0")))
        closed_pnl = float(Decimal(str(item.get("closedPnl") or "0")))
        ts_ms = int(item.get("time") or 0)
        crossed = item.get("crossed")
        role = "TAKER" if crossed is True else ("MAKER" if crossed is False else "UNKNOWN")
        ev = "LIQUIDATION" if item.get("liquidation") else "TRADE"
        tid = str(item.get("tid") or idx)

        if ":" in raw_coin:
            asset_cls = "hip3_perp"
            canonical_sym = coin_up
        elif raw_coin.startswith("@"):
            asset_cls = "crypto_spot"
            canonical_sym = raw_coin
        else:
            asset_cls = "crypto_perp"
            canonical_sym = coin_up if coin_up.endswith("USDT") else f"{coin_up}USDT"

        # Value non-USDC feeToken in USD (e.g., spot base-asset fee in UETH) & deduct base_fee_qty from spot BUY
        base_fee_qty = 0.0
        if fee_token in USD_STABLECOINS:
            fee_usd = fee_raw
        elif asset_cls == "crypto_spot" and side == "BUY":
            fee_usd = fee_raw * px
            base_fee_qty = fee_raw
        else:
            fee_usd = fee_raw * px if px > 0 else fee_raw

        sp_raw = item.get("startPosition")
        sp_qty = float(Decimal(str(sp_raw))) if sp_raw is not None else None

        fills.append(
            CanonicalFill(
                canonical_fill_id=make_canonical_id("hyperliquid", address, tid, idx),
                venue="hyperliquid",
                account_id=address,
                asset_class=asset_cls,
                raw_symbol=raw_coin,  # Preserve exact API casing (`xyz:EWY`, `@151`)
                canonical_symbol=canonical_sym,
                event_type=ev,
                side=side,
                order_type="MARKET" if role == "TAKER" else ("LIMIT" if role == "MAKER" else "UNKNOWN"),
                timestamp_ms=ts_ms,
                qty=sz,
                price=px,
                notional_quote=sz * px,
                quote_currency="USDC",
                fee_quote=fee_usd,
                fee_usd=fee_usd,
                fee_currency=fee_token,
                base_fee_qty=base_fee_qty,
                builder_fee_quote=builder_fee,
                venue_realized_pnl=closed_pnl,
                start_position_qty=sp_qty,
                liquidity_role=role,
                native_fill_id=tid,
                native_order_id=str(item.get("oid")) if item.get("oid") is not None else None,
                tx_hash=item.get("hash"),
                seq_tiebreaker=idx,
                ingestion_source="hyperliquid_info",
                raw_payload=item,
            )
        )

    cashflows: list[CashflowEvent] = []
    if (root / "hl_funding.json").exists():
        raw_funding = json.loads((root / "hl_funding.json").read_text(encoding="utf-8"))
        for item in raw_funding:
            delta = item.get("delta") or {}
            raw_coin = str(delta.get("coin") or "")
            coin_up = raw_coin.upper()
            canonical_sym = coin_up if coin_up.endswith("USDT") or ":" in raw_coin or raw_coin.startswith("@") else f"{coin_up}USDT"
            ts_ms = int(item.get("time") or 0)
            usdc = float(Decimal(str(delta.get("usdc") or "0")))
            szi = float(Decimal(str(delta.get("szi") or "0")))
            fr = float(Decimal(str(delta.get("fundingRate") or "0")))
            n_samples = delta.get("nSamples")
            # Daily-aggregated historical funding (00:00:00 UTC with nSamples != null) spans the full UTC day
            interval_end = (ts_ms + 86_400_000) if n_samples is not None else None
            cashflows.append(
                CashflowEvent(
                    cashflow_id=make_canonical_id("hyperliquid", address, "FUNDING", raw_coin, ts_ms),
                    venue="hyperliquid",
                    account_id=address,
                    event_type="FUNDING",
                    timestamp_ms=ts_ms,
                    interval_end_ts_ms=interval_end,
                    amount_quote=usdc,
                    quote_currency="USDC",
                    canonical_symbol=canonical_sym,
                    funding_rate=fr,
                    position_qty_snap=szi,
                    raw_payload=item,
                )
            )

    # Optional non-funding ledger updates (deposits/withdrawals & spot transfers)
    spot_withdrawals: list[dict[str, Any]] = []
    if (root / "hl_ledger_updates.json").exists():
        try:
            updates = json.loads((root / "hl_ledger_updates.json").read_text(encoding="utf-8"))
            addr_low = address.lower()
            for idx, u in enumerate(updates if isinstance(updates, list) else []):
                delta = u.get("delta") or {}
                utype = str(delta.get("type") or "")
                ts_ms = int(u.get("time") or 0)
                # Ignore internal perp<->spot class transfers within the same unified account
                if utype == "accountClassTransfer":
                    continue
                if utype == "deposit":
                    amt = abs(float(Decimal(str(delta.get("usdc") or "0"))))
                    cashflows.append(
                        CashflowEvent(
                            cashflow_id=make_canonical_id("hyperliquid", address, "DEPOSIT", ts_ms, amt, idx),
                            venue="hyperliquid",
                            account_id=address,
                            event_type="DEPOSIT",
                            timestamp_ms=ts_ms,
                            amount_quote=amt,
                            quote_currency="USDC",
                            raw_payload=u,
                        )
                    )
                elif utype == "withdraw":
                    amt = abs(float(Decimal(str(delta.get("usdc") or "0"))))
                    cashflows.append(
                        CashflowEvent(
                            cashflow_id=make_canonical_id("hyperliquid", address, "WITHDRAWAL", ts_ms, amt, idx),
                            venue="hyperliquid",
                            account_id=address,
                            event_type="WITHDRAWAL",
                            timestamp_ms=ts_ms,
                            amount_quote=-amt,
                            quote_currency="USDC",
                            raw_payload=u,
                        )
                    )
                elif utype in ("vaultDeposit", "vaultCreate", "vaultWithdraw", "vaultDistribution"):
                    raw_amt = (
                        delta.get("netWithdrawnUsd")
                        if delta.get("netWithdrawnUsd") not in (None, "")
                        else (
                            delta.get("requestedUsd")
                            if delta.get("requestedUsd") not in (None, "")
                            else (
                                delta.get("usdc")
                                if delta.get("usdc") not in (None, "")
                                else delta.get("amount")
                            )
                        )
                    )
                    amt = abs(float(Decimal(str(raw_amt or "0"))))
                    if amt <= 0.0:
                        continue
                    vault_addr = str(delta.get("vault") or "").strip().lower()
                    # Vault perspective (`vault == addr_low`): vaultDeposit/vaultCreate are inflows (+DEPOSIT),
                    # vaultWithdraw/vaultDistribution are outflows (-WITHDRAWAL). Personal wallet flips sign (`M-02`).
                    is_vault_self = (vault_addr == addr_low) if vault_addr else True
                    is_vault_inflow = utype in ("vaultDeposit", "vaultCreate")
                    is_deposit = is_vault_inflow if is_vault_self else (not is_vault_inflow)
                    ev_type = "DEPOSIT" if is_deposit else "WITHDRAWAL"
                    signed_amt = amt if is_deposit else -amt
                    cashflows.append(
                        CashflowEvent(
                            cashflow_id=make_canonical_id("hyperliquid", address, ev_type, utype, ts_ms, amt, idx),
                            venue="hyperliquid",
                            account_id=address,
                            event_type=ev_type,
                            timestamp_ms=ts_ms,
                            amount_quote=signed_amt,
                            quote_currency="USDC",
                            raw_payload=u,
                        )
                    )
                elif utype in ("send", "spotTransfer", "internalTransfer"):
                    src = str(delta.get("user") or "").lower()
                    dst = str(delta.get("destination") or "").lower()
                    if src == dst:
                        continue
                    usdc_val = abs(float(Decimal(str(delta.get("usdcValue") or delta.get("amount") or "0"))))
                    tok = str(delta.get("token") or "USDC").upper()
                    amt_tok = abs(float(Decimal(str(delta.get("amount") or "0"))))
                    if dst == addr_low and usdc_val > 0:
                        cashflows.append(
                            CashflowEvent(
                                cashflow_id=make_canonical_id("hyperliquid", address, "DEPOSIT", ts_ms, usdc_val, idx),
                                venue="hyperliquid",
                                account_id=address,
                                event_type="DEPOSIT",
                                timestamp_ms=ts_ms,
                                amount_quote=usdc_val,
                                quote_currency="USDC",
                                raw_payload=u,
                            )
                        )
                    elif src == addr_low and usdc_val > 0:
                        cashflows.append(
                            CashflowEvent(
                                cashflow_id=make_canonical_id("hyperliquid", address, "WITHDRAWAL", ts_ms, usdc_val, idx),
                                venue="hyperliquid",
                                account_id=address,
                                event_type="WITHDRAWAL",
                                timestamp_ms=ts_ms,
                                amount_quote=-usdc_val,
                                quote_currency="USDC",
                                raw_payload=u,
                            )
                        )
                        if tok not in USD_STABLECOINS and amt_tok > 0:
                            spot_withdrawals.append({"ts_ms": ts_ms, "token": tok, "amount": amt_tok, "usdc_val": usdc_val})
        except Exception:
            pass

    norm_fills, positions = reconstruct_round_trips_from_fills(fills, cashflows)

    # Close open spot positions that were withdrawn out of the wallet shortly after purchase
    for p in positions:
        if p.asset_class == "crypto_spot" and p.status in ("OPEN", "PARTIALLY_CLOSED"):
            rem_qty = p.total_entry_qty - p.total_exit_qty
            for sw in spot_withdrawals:
                if sw["ts_ms"] >= p.open_ts_ms and abs(sw["amount"] - rem_qty) <= max(1e-4, rem_qty * 0.015):
                    p.status = "TRANSFERRED_OUT"
                    p.close_ts_ms = sw["ts_ms"]
                    p.hold_duration_sec = (sw["ts_ms"] - p.open_ts_ms) / 1000.0
                    if "spot_transferred_out" not in p.flags:
                        p.flags.append("spot_transferred_out")
                    break

    terminal_balance = _extract_hl_unified_terminal_balance(root)
    equity_curve = reconstruct_equity_rollback(
        positions, cashflows, terminal_balance_usd=terminal_balance
    )

    # Compute fill-reconstructed reconciliation audit summary
    pnl_diffs = [p.venue_pnl_diff for p in positions if p.venue_pnl_diff is not None and p.status == "CLOSED"]
    unattr_funding = sum(
        cf.amount_quote for cf in cashflows if cf.event_type == "FUNDING" and cf.round_trip_id is None
    )
    trunc_books = sum(1 for p in positions if "mid_position_truncated_open" in p.flags)
    reconcile_summary = {
        "status": "reconstructed_from_fills",
        "total_fills": len(norm_fills),
        "start_position_discontinuities": sp_discontinuities,
        "mid_position_truncated_books": trunc_books,
        "sum_reconstructed_gross_pnl": round(sum(p.gross_pnl_quote for p in positions if p.status == "CLOSED"), 4),
        "total_venue_pnl_diff": round(sum(pnl_diffs), 4) if pnl_diffs else 0.0,
        "max_abs_venue_pnl_diff": round(max((abs(d) for d in pnl_diffs), default=0.0), 4),
        "unattributed_funding_usd": round(unattr_funding, 4),
        "residuals_count": 0,
        "residuals": [],
    }

    return LedgerBundle(
        name=slug,
        venue="hyperliquid",
        account_id=address,
        source_path=str(root),
        source_sha256=compute_path_sha256(str(root)),
        fills=norm_fills,
        positions=positions,
        cashflows=cashflows,
        equity_curve=equity_curve,
        metadata={
            "history_truncated": bool(meta.get("history_truncated")),
            "terminal_balance_usd": terminal_balance,
            "reconcile_summary": reconcile_summary,
        },
    )
