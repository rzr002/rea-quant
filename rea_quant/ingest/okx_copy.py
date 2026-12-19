"""Native unauthenticated OKX v5 Copy-Trade SWAP ingest connector (`M-01`, v0.4.0)."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rea_quant.ingest.reconstruct import reconstruct_equity_rollback
from rea_quant.schema import CanonicalPosition, LedgerBundle, make_canonical_id

OKX_API_BASE = "https://www.okx.com/api/v5"
_DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; rea-quant/0.4)",
    "Accept": "application/json",
}
_USD_QUOTES = frozenset({"USD", "USDT", "USDC", "USDG"})


def _okx_get_json(url: str, retries: int = 4, base_sleep: float = 0.5, timeout: int = 25) -> dict[str, Any]:
    """Perform polite unauthenticated OKX v5 GET with rate-limit/transient retry."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=_DEFAULT_HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            if isinstance(doc, dict):
                code = str(doc.get("code") or "")
                if code == "0":
                    return doc
                # 50011 = OKX rate limit too many requests
                if code in ("50011", "50013") and attempt < retries - 1:
                    time.sleep(base_sleep * (2**attempt))
                    continue
                return doc
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(base_sleep * (2**attempt))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(base_sleep * (2**attempt))
                continue
            raise
    if last_err is not None:
        raise last_err
    return {"code": "-1", "data": []}


def normalize_okx_symbol(inst_id: str) -> str:
    """Generically normalize OKX SWAP instrument IDs (e.g. `BTC-USDT-SWAP` -> `BTCUSDT`)."""
    s = str(inst_id or "").strip().upper()
    if s.endswith("-SWAP"):
        s = s[:-5]
    elif s.endswith("-PERP"):
        s = s[:-5]
    return s.replace("-", "")


def fetch_okx_copy_trader(
    unique_code: str,
    out_dir: str | Path,
    max_pages: int = 20,
    sleep_sec: float = 0.25,
) -> Path:
    """Fetch public OKX v5 SWAP copy-trader subpositions, instruments, stats & weekly PnL (no API key)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    q_code = urllib.parse.quote(str(unique_code).strip(), safe="")

    # 1. Public SWAP instruments map (`instId -> {ctVal, ctMult, ctValCcy, settleCcy, tickSz, lotSz}`)
    inst_map: dict[str, dict[str, Any]] = {}
    try:
        inst_res = _okx_get_json(f"{OKX_API_BASE}/public/instruments?instType=SWAP")
        for row in inst_res.get("data") or []:
            iid = str(row.get("instId") or "").strip()
            if not iid:
                continue
            inst_map[iid] = {
                "instId": iid,
                "ctVal": row.get("ctVal"),
                "ctMult": row.get("ctMult"),
                "ctValCcy": row.get("ctValCcy"),
                "settleCcy": row.get("settleCcy"),
                "tickSz": row.get("tickSz"),
                "lotSz": row.get("lotSz"),
            }
    except Exception:
        inst_map = {}
    (out / "okx_instruments.json").write_text(json.dumps(inst_map, indent=2, ensure_ascii=False), encoding="utf-8")
    time.sleep(sleep_sec)

    # 2. Paginated closed/historical subpositions deduplicated by `subPosId`
    positions_by_id: dict[str, dict[str, Any]] = {}
    after_cursor: str | None = None
    pages_fetched = 0
    truncated = False
    for _ in range(max(1, int(max_pages))):
        url = (
            f"{OKX_API_BASE}/copytrading/public-subpositions-history"
            f"?instType=SWAP&uniqueCode={q_code}&limit=100"
        )
        if after_cursor:
            url += f"&after={urllib.parse.quote(after_cursor, safe='')}"
        res = _okx_get_json(url)
        if str(res.get("code") or "") != "0":
            break
        batch = res.get("data") or []
        if not isinstance(batch, list) or not batch:
            break
        pages_fetched += 1
        prev_len = len(positions_by_id)
        for item in batch:
            spid = str(item.get("subPosId") or "")
            if not spid:
                spid = make_canonical_id(
                    "okx_copy",
                    unique_code,
                    item.get("instId"),
                    item.get("openTime"),
                    item.get("closeTime"),
                    item.get("subPos"),
                )
            positions_by_id[spid] = item
        last_id = str(batch[-1].get("subPosId") or "")
        if len(batch) < 100 or len(positions_by_id) == prev_len or not last_id or last_id == after_cursor:
            break
        after_cursor = last_id
        time.sleep(sleep_sec)
    else:
        truncated = True

    positions_list = sorted(
        positions_by_id.values(),
        key=lambda x: (int(x.get("openTime") or 0), str(x.get("subPosId") or "")),
    )
    (out / "okx_positions.json").write_text(
        json.dumps(positions_list, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Public copy-trading stats (`lastDays=4` = 90d window in OKX v5)
    stats_data: Any = []
    try:
        st_res = _okx_get_json(
            f"{OKX_API_BASE}/copytrading/public-stats?instType=SWAP&uniqueCode={q_code}&lastDays=4"
        )
        if str(st_res.get("code") or "") == "0":
            stats_data = st_res.get("data") or []
    except Exception:
        stats_data = []
    (out / "okx_stats.json").write_text(json.dumps(stats_data, indent=2, ensure_ascii=False), encoding="utf-8")
    time.sleep(sleep_sec)

    # 4. Best-effort public weekly PnL
    weekly_data: Any = []
    try:
        wk_res = _okx_get_json(
            f"{OKX_API_BASE}/copytrading/public-weekly-pnl?instType=SWAP&uniqueCode={q_code}"
        )
        if str(wk_res.get("code") or "") == "0":
            weekly_data = wk_res.get("data") or []
    except Exception:
        weekly_data = []
    (out / "okx_weekly_pnl.json").write_text(json.dumps(weekly_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Fetch metadata
    meta_doc = {
        "venue": "okx_copy",
        "uniqueCode": str(unique_code).strip(),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "positions_count": len(positions_list),
        "instruments_count": len(inst_map),
        "pages_fetched": pages_fetched,
        "truncated": truncated,
    }
    (out / "okx_meta.json").write_text(json.dumps(meta_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def _load_instruments_map(root: Path) -> tuple[dict[str, dict[str, Any]], bool]:
    """Load `okx_instruments.json` supporting both `{instId: {...}}` dict and raw OKX list formats."""
    inst_path = root / "okx_instruments.json"
    if not inst_path.exists():
        return {}, False
    try:
        raw = json.loads(inst_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, False
    if isinstance(raw, dict):
        if "data" in raw and isinstance(raw["data"], list):
            return {str(r["instId"]): r for r in raw["data"] if isinstance(r, dict) and r.get("instId")}, True
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}, True
    if isinstance(raw, list):
        return {str(r["instId"]): r for r in raw if isinstance(r, dict) and r.get("instId")}, True
    return {}, False


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val in (None, "", "null"):
        return default
    try:
        return float(val)
    except Exception:
        return default


def load_okx_copy_dir(path: str | Path, name: str | None = None) -> LedgerBundle:
    """Load a fetched OKX v5 copy-trade directory into a canonical `LedgerBundle` with exact `ctVal * ctMult` sizing."""
    root = Path(path)
    pos_path = root / "okx_positions.json"
    if not pos_path.exists():
        raise FileNotFoundError(f"Missing okx_positions.json in {root}")

    raw_bytes = pos_path.read_bytes()
    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    raw_parsed = json.loads(raw_bytes.decode("utf-8"))
    raw_positions = (
        raw_parsed.get("data", []) if isinstance(raw_parsed, dict) else (raw_parsed if isinstance(raw_parsed, list) else [])
    )

    meta_doc: dict[str, Any] = {}
    if (root / "okx_meta.json").exists():
        try:
            m = json.loads((root / "okx_meta.json").read_text(encoding="utf-8"))
            if isinstance(m, dict):
                meta_doc = m
        except Exception:
            pass

    stats_doc: Any = None
    if (root / "okx_stats.json").exists():
        try:
            stats_doc = json.loads((root / "okx_stats.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    weekly_doc: Any = None
    if (root / "okx_weekly_pnl.json").exists():
        try:
            weekly_doc = json.loads((root / "okx_weekly_pnl.json").read_text(encoding="utf-8"))
        except Exception:
            pass

    inst_map, has_instruments_file = _load_instruments_map(root)
    unique_code = str(meta_doc.get("uniqueCode") or root.name)
    bundle_name = name or root.name

    # Deduplicate by subPosId (fallback to composite key)
    dedup_items: dict[str, dict[str, Any]] = {}
    for item in raw_positions:
        if not isinstance(item, dict):
            continue
        spid = str(item.get("subPosId") or "")
        if not spid:
            spid = make_canonical_id(
                "okx_copy",
                unique_code,
                item.get("instId"),
                item.get("openTime"),
                item.get("closeTime"),
                item.get("subPos"),
            )
        dedup_items[spid] = item

    positions: list[CanonicalPosition] = []
    missing_inst_syms: set[str] = set()

    for spid, item in dedup_items.items():
        inst_id = str(item.get("instId") or "").strip()
        if not inst_id:
            continue
        canonical_sym = normalize_okx_symbol(inst_id)

        open_ts = int(_safe_float(item.get("openTime"), 0.0))
        close_ts_raw = item.get("closeTime")
        close_ts_val = int(_safe_float(close_ts_raw, 0.0)) if close_ts_raw not in (None, "", "0", 0) else 0
        close_ts: int | None = close_ts_val if close_ts_val > 0 else None
        status = "CLOSED" if close_ts is not None else "OPEN"

        open_px = _safe_float(item.get("openAvgPx"), 0.0)
        close_px_raw = item.get("closeAvgPx")
        close_px: float | None = (
            _safe_float(close_px_raw, 0.0)
            if (status == "CLOSED" and close_px_raw not in (None, "", "0", 0))
            else None
        )
        if close_px is not None and close_px <= 0.0:
            close_px = None

        sub_pos_raw = _safe_float(item.get("subPos"), 0.0)
        net_pnl = _safe_float(item.get("pnl"), 0.0)
        pnl_ratio = _safe_float(item.get("pnlRatio"), 0.0)
        lever_raw = item.get("lever")
        leverage = _safe_float(lever_raw, 0.0) if lever_raw not in (None, "") else None
        if leverage is not None and leverage <= 0.0:
            leverage = None

        # Direction handling for `long`, `short`, and `net` one-way mode
        pos_side = str(item.get("posSide") or "net").strip().lower()
        if pos_side == "long":
            direction = "LONG"
        elif pos_side == "short":
            direction = "SHORT"
        else:
            if sub_pos_raw < 0.0:
                direction = "SHORT"
            elif close_px is not None and open_px > 0.0 and abs(close_px - open_px) > 1e-12 and abs(net_pnl) > 1e-12:
                direction = "LONG" if ((close_px - open_px) * net_pnl >= 0.0) else "SHORT"
            else:
                direction = "LONG"

        # Exact contract-size conversion via `okx_instruments.json` (`M-01`)
        inst_meta = inst_map.get(inst_id)
        if inst_meta is not None:
            ct_val = _safe_float(inst_meta.get("ctVal"), 1.0)
            ct_mult = _safe_float(inst_meta.get("ctMult"), 1.0)
            ct_val_ccy = str(inst_meta.get("ctValCcy") or "").strip().upper()
            if ct_val <= 0.0:
                ct_val = 1.0
            if ct_mult <= 0.0:
                ct_mult = 1.0
        else:
            missing_inst_syms.add(inst_id)
            ct_val = 1.0
            ct_mult = 1.0
            ct_val_ccy = ""

        contracts = abs(sub_pos_raw)
        if ct_val_ccy in _USD_QUOTES:
            # Inverse / USD-value contract: notional_usd = contracts * ctVal * ctMult
            notional_usd = contracts * ct_val * ct_mult
            base_qty = (notional_usd / open_px) if open_px > 1e-12 else 0.0
        else:
            # Standard linear USDT-margined SWAP: base_qty = contracts * ctVal * ctMult
            base_qty = contracts * ct_val * ct_mult
            notional_usd = base_qty * open_px

        signed_dir = 1 if direction == "LONG" else -1
        if close_px is not None and open_px > 0.0 and base_qty > 0.0:
            gross_pnl = signed_dir * base_qty * (close_px - open_px)
            implied_cost: float | None = gross_pnl - net_pnl
        else:
            gross_pnl = net_pnl
            implied_cost = None

        if notional_usd > 1e-9:
            ret_unlev = net_pnl / notional_usd
        elif pnl_ratio != 0.0:
            ret_unlev = pnl_ratio / max(leverage or 1.0, 1.0)
        else:
            ret_unlev = 0.0

        hold_sec = (
            max(0.0, (close_ts - open_ts) / 1000.0)
            if (close_ts is not None and open_ts > 0 and close_ts >= open_ts)
            else None
        )

        positions.append(
            CanonicalPosition(
                round_trip_id=make_canonical_id("okx_copy", unique_code, spid),
                venue="okx_copy",
                account_id=unique_code,
                asset_class="crypto_perp",
                canonical_symbol=canonical_sym,
                raw_symbol=inst_id,
                native_position_id=spid,
                direction=direction,
                status=status,
                open_ts_ms=open_ts,
                close_ts_ms=close_ts,
                hold_duration_sec=hold_sec,
                entry_order_count=1,
                exit_order_count=1 if status == "CLOSED" else 0,
                raw_fill_count=0,
                max_qty=base_qty,
                total_entry_qty=base_qty,
                total_exit_qty=base_qty if status == "CLOSED" else 0.0,
                avg_entry_price=open_px,
                initial_entry_price=open_px,
                avg_exit_price=close_px,
                peak_notional_usd=notional_usd,
                gross_pnl_quote=gross_pnl,
                total_fees_quote=0.0,
                total_funding_quote=0.0,
                net_pnl_quote=net_pnl,
                implied_total_cost_quote=implied_cost,
                return_pct_unlev=ret_unlev,
                leverage=leverage,
                entry_mode="UNCOVERED",
            )
        )

    positions.sort(key=lambda p: (p.open_ts_ms, p.round_trip_id))
    equity_curve = reconstruct_equity_rollback(positions, [])

    warnings_meta: list[str] = []
    if not has_instruments_file:
        warnings_meta.append("MISSING_OKX_INSTRUMENTS_JSON_CTVAL_FALLBACK_1")
    elif missing_inst_syms:
        warnings_meta.append(
            f"MISSING_OKX_INSTRUMENT_METADATA:{','.join(sorted(missing_inst_syms)[:10])}"
        )

    metadata: dict[str, Any] = {
        "okx_meta": meta_doc,
        "okx_stats": stats_doc,
        "okx_weekly_pnl": weekly_doc,
        "okx_instruments_loaded": has_instruments_file,
        "okx_instruments_warnings": warnings_meta,
        "reconcile_summary": {
            "status": "position_only_okx_copy",
            "positions_count": len(positions),
            "truncated": bool(meta_doc.get("truncated", False)),
        },
    }

    return LedgerBundle(
        name=bundle_name,
        venue="okx_copy",
        account_id=unique_code,
        source_path=str(root),
        source_sha256=source_sha,
        fills=[],
        positions=positions,
        cashflows=[],
        equity_curve=equity_curve,
        metadata=metadata,
    )
