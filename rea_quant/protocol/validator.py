"""Conformance validator (`rea-quant check`) enforcing 10 STRATEGY.md v1 structural & epistemic invariants."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

_REL_PATH_RE = re.compile(r"^(?!/)(?!.*(^|/)\.\.(/|$))")
_TRADE_LINE_RE = re.compile(r"^#(\d+)\s+\S+\.\.\S+(?:\s+\|\s+[a-z0-9_~-]+\s+[^|]+)+$")


def _parse_frontmatter(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"{path.name}: missing YAML frontmatter")
    parts = text.split("\n---\n", 1)
    if len(parts) != 2:
        raise ValueError(f"{path.name}: malformed YAML frontmatter delimiter")
    meta = yaml.safe_load(parts[0][4:])
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        raise ValueError(f"{path.name}: YAML frontmatter must be a mapping, got {type(meta).__name__}")
    return meta, parts[1]


def _extract_fenced(body: str, info: str) -> str | None:
    m = re.search(rf"```{re.escape(info)}\n(.*?)\n```", body, flags=re.DOTALL)
    return m.group(1) if m else None


_FEASIBILITY_TIER_BY_LIGHT = {
    "GREEN": "LOW_RETAIL_VIABLE",
    "YELLOW": "MEDIUM_NEEDS_TICK_DATA",
    "RED": "HIGH_INSTITUTIONAL_BARRIER",
    "BLACK": "REJECTED_DISCRETIONARY",
}
_VALID_TRAFFIC_LIGHTS = frozenset(_FEASIBILITY_TIER_BY_LIGHT.keys())
_VALID_TIERS = frozenset(_FEASIBILITY_TIER_BY_LIGHT.values())


def _validate_text_spec_package(root: Path, card: dict[str, Any], body: str) -> dict[str, Any]:
    """Validate a `source_mode: text_spec` STRATEGY.md package against 8 epistemic & structural invariants."""
    from rea_quant.reverse.kernels import validate_entry_filters, validate_kernel_params
    from rea_quant.reverse.stats_lockbox import TOOL_PRIMITIVE_GAP_CODES

    errors: list[str] = []

    # 1. Required frontmatter keys & strategymd == 1
    for req_key in ("strategymd", "source_mode", "name", "source", "feasibility", "inferred", "disclaimer"):
        if req_key not in card:
            errors.append(f"Invariant 1: STRATEGY.md frontmatter missing required key `{req_key}`")
    if card.get("strategymd") != 1:
        errors.append(f"Invariant 1: expected strategymd == 1, got {card.get('strategymd')}")

    # 2. 4-color feasibility gate validity & bidirectional traffic_light <-> tier consistency
    feas = card.get("feasibility") if isinstance(card.get("feasibility"), dict) else {}
    tl = str(feas.get("traffic_light") or "").strip().upper()
    tier = str(feas.get("tier") or "").strip()
    if tl not in _VALID_TRAFFIC_LIGHTS:
        errors.append(f"Invariant 2: invalid feasibility.traffic_light `{tl}` (expected GREEN|YELLOW|RED|BLACK)")
    if tier not in _VALID_TIERS:
        errors.append(f"Invariant 2: invalid feasibility.tier `{tier}`")
    if tl in _FEASIBILITY_TIER_BY_LIGHT and tier in _VALID_TIERS and _FEASIBILITY_TIER_BY_LIGHT[tl] != tier:
        errors.append(
            f"Invariant 2: inconsistent feasibility mapping traffic_light={tl} vs tier={tier} "
            f"(expected {_FEASIBILITY_TIER_BY_LIGHT[tl]})"
        )

    # 3. Body provenance separation (Explicit Rules vs Inferred ~ vs Claimed Performance)
    body_l = body.lower()
    if "explicit rules" not in body_l and "原文明确规则" not in body_l:
        errors.append("Invariant 3: STRATEGY.md body missing Explicit Rules section")
    if "inferred" not in body_l and "推断" not in body_l:
        errors.append("Invariant 3: STRATEGY.md body missing Inferred Parameters (`~`) section")
    if "claimed" not in body_l and "宣称" not in body_l:
        errors.append("Invariant 3: STRATEGY.md body missing Claimed Performance section")

    # 4. strategy_spec.json exists, parses cleanly, matches source_mode & feasibility (no gate bypass!)
    sj = root / "strategy_spec.json"
    spec: dict[str, Any] = {}
    if not sj.exists():
        errors.append("Invariant 4: missing strategy_spec.json")
    else:
        try:
            spec = json.loads(sj.read_text(encoding="utf-8"))
            if not isinstance(spec, dict):
                raise ValueError("strategy_spec.json root must be a JSON object")
            if str(spec.get("source_mode") or "").strip().lower() != "text_spec":
                errors.append("Invariant 4: strategy_spec.json must declare `source_mode: 'text_spec'`")
            spec_feas = spec.get("feasibility")
            if not isinstance(spec_feas, dict) or not spec_feas:
                errors.append("Invariant 4: strategy_spec.json missing required `feasibility` block")
            else:
                spec_tl = str(spec_feas.get("traffic_light") or "").strip().upper()
                spec_tier = str(spec_feas.get("tier") or "").strip()
                if spec_tl not in _VALID_TRAFFIC_LIGHTS or spec_tier not in _VALID_TIERS:
                    errors.append(
                        f"Invariant 4: strategy_spec.json has invalid feasibility "
                        f"(traffic_light={spec_tl!r}, tier={spec_tier!r})"
                    )
                elif _FEASIBILITY_TIER_BY_LIGHT[spec_tl] != spec_tier:
                    errors.append(
                        f"Invariant 4: strategy_spec.json inconsistent feasibility "
                        f"traffic_light={spec_tl} vs tier={spec_tier}"
                    )
                if tl and spec_tl and spec_tl != tl:
                    errors.append(f"Invariant 4: traffic_light mismatch STRATEGY.md={tl} vs strategy_spec.json={spec_tl}")
                if tier and spec_tier and spec_tier != tier:
                    errors.append(f"Invariant 4: tier mismatch STRATEGY.md={tier} vs strategy_spec.json={spec_tier}")
                if tl in ("RED", "BLACK") and not (spec_feas.get("barrier_codes") or []):
                    errors.append(f"Invariant 6: strategy_spec.json {tl} spec must declare non-empty feasibility.barrier_codes")
            if tl in ("GREEN", "YELLOW"):
                for k in ("archetype", "kernel_params", "faithful_spec", "hardened_spec"):
                    if k not in spec:
                        errors.append(f"Invariant 4: GREEN/YELLOW strategy_spec.json missing `{k}`")
                raw_filters = spec.get("entry_filters")
                if raw_filters:
                    validate_entry_filters(raw_filters)
                for kp_name, kp_val in (spec.get("kernel_params") or {}).items():
                    if isinstance(kp_val, dict):
                        validate_kernel_params(str(kp_name), kp_val)
                        if kp_val.get("entry_filters"):
                            validate_entry_filters(kp_val["entry_filters"])
        except Exception as exc:
            errors.append(f"Invariant 4: invalid strategy_spec.json ({exc})")

    # 5. Epistemic integrity on BLACK Discretionary Reject Gate
    if tl == "BLACK" or tier == "REJECTED_DISCRETIONARY":
        if (card.get("inferred") or {}).get("primary_archetype") != "discretionary_or_unobservable":
            errors.append("Invariant 5: BLACK discretionary spec must map to primary_archetype='discretionary_or_unobservable'")

    # 6. RED / BLACK specs must provide explicit non-empty barrier_codes; RED must not be solely UNSUPPORTED_KERNEL_PRIMITIVE
    if tl in ("RED", "BLACK") or tier in ("HIGH_INSTITUTIONAL_BARRIER", "REJECTED_DISCRETIONARY"):
        bc_list = [str(c).strip() for c in (feas.get("barrier_codes") or []) if str(c).strip()]
        if not bc_list:
            errors.append(f"Invariant 6: {tl or tier} spec must declare non-empty feasibility.barrier_codes")
        elif (tl == "RED" or tier == "HIGH_INSTITUTIONAL_BARRIER") and all(c in TOOL_PRIMITIVE_GAP_CODES for c in bc_list):
            errors.append(
                f"Invariant 6: RED/HIGH_INSTITUTIONAL_BARRIER cannot cite only tool-gap code(s) {bc_list}; "
                "separate UNSUPPORTED_KERNEL_PRIMITIVE from institutional barriers"
            )

    # 7. strategymd-map relative-only paths (if present) & target existence
    map_block = _extract_fenced(body, "strategymd-map")
    if map_block is not None:
        for ln in map_block.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            cols = [c.strip() for c in ln.split("|")]
            if len(cols) != 3:
                errors.append(f"Invariant 7: malformed map row `{ln}`")
                continue
            rel = cols[0]
            if not _REL_PATH_RE.match(rel):
                errors.append(f"Invariant 7: illegal non-relative path `{rel}` in map")
            elif "*" not in rel and not (root / rel).exists():
                errors.append(f"Invariant 7: mapped path `{rel}` does not exist under package root")

    # 8. Non-empty compliance disclaimer
    if not str(card.get("disclaimer") or "").strip():
        errors.append("Invariant 8: empty compliance disclaimer")

    return {
        "ok": len(errors) == 0,
        "source_mode": "text_spec",
        "checks_total": 8,
        "errors": errors,
    }


def validate_strategy_package(pkg_dir: str | Path) -> dict[str, Any]:
    """Validate a `STRATEGY.md` package against Ledger Mode (10 invariants) or Text/Spec Mode (8 invariants)."""
    root = Path(pkg_dir)
    errors: list[str] = []

    # 1. STRATEGY.md root card
    root_md = root / "STRATEGY.md"
    if not root_md.exists():
        return {"ok": False, "errors": ["Missing STRATEGY.md at package root"], "checks_passed": 0}
    try:
        card, body = _parse_frontmatter(root_md)
    except Exception as exc:
        return {"ok": False, "errors": [str(exc)], "checks_passed": 0}

    if str(card.get("source_mode") or "ledger").strip().lower() == "text_spec":
        return _validate_text_spec_package(root, card, body)

    for req_key in ("strategymd", "name", "positions", "metrics", "botness", "inferred", "disclaimer"):
        if req_key not in card:
            errors.append(f"Invariant 1: STRATEGY.md frontmatter missing required key `{req_key}`")
    if card.get("strategymd") != 1:
        errors.append(f"Invariant 1: expected strategymd == 1, got {card.get('strategymd')}")

    # 2. strategymd-map covers all strategy/*.md (and strategy/trades/*.md when sharded) with relative-only paths
    map_block = _extract_fenced(body, "strategymd-map")
    mapped_paths: set[str] = set()
    sdir = root / "strategy"
    shard_dir = sdir / "trades"
    shard_files = sorted(shard_dir.glob("*.md")) if shard_dir.exists() else []

    if map_block is None:
        errors.append("Invariant 2: missing ```strategymd-map``` block in STRATEGY.md")
    else:
        for ln in map_block.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            cols = [c.strip() for c in ln.split("|")]
            if len(cols) != 3:
                errors.append(f"Invariant 2: malformed map row `{ln}`")
                continue
            rel = cols[0]
            if not _REL_PATH_RE.match(rel):
                errors.append(f"Invariant 2: illegal non-relative path `{rel}` in map")
            mapped_paths.add(rel)

        if sdir.exists():
            for md in sorted(sdir.glob("*.md")):
                rel = f"strategy/{md.name}"
                if rel not in mapped_paths:
                    errors.append(f"Invariant 2: unmapped file `{rel}` missing from strategymd-map")
            if shard_files and "strategy/trades/*.md" not in mapped_paths:
                # Also accept explicit listing of every shard
                missing_shards = [f"strategy/trades/{sf.name}" for sf in shard_files if f"strategy/trades/{sf.name}" not in mapped_paths]
                if missing_shards:
                    errors.append("Invariant 2: sharded trade files missing `strategy/trades/*.md` entry in strategymd-map")

    # 3. Every strategy/*.md (and strategy/trades/*.md) has valid frontmatter with strategymd: 1, part, tokens > 0
    if sdir.exists():
        for md in list(sorted(sdir.glob("*.md"))) + shard_files:
            try:
                m, _ = _parse_frontmatter(md)
                if m.get("strategymd") != 1 or not m.get("part") or not isinstance(m.get("tokens"), int) or m["tokens"] <= 0:
                    errors.append(f"Invariant 3: invalid frontmatter in {md.name}")
            except Exception as exc:
                errors.append(f"Invariant 3: {exc}")

    # 4 & 5. Trade ledger line count == card.positions, strictly increasing #n, strict grammar (single OR sharded)
    trades_md = sdir / "trades.md"
    trade_sources: list[Path] = []
    if trades_md.exists():
        trade_sources = [trades_md]
    elif shard_files:
        trade_sources = shard_files

    if not trade_sources:
        errors.append("Invariant 4: missing strategy/trades.md or strategy/trades/*.md shards")
    else:
        all_tlines: list[str] = []
        for tsrc in trade_sources:
            try:
                _, tbody = _parse_frontmatter(tsrc)
            except Exception as exc:
                errors.append(f"Invariant 4: {exc}")
                continue
            tblock = _extract_fenced(tbody, "strategymd-trades")
            if tblock is None:
                errors.append(f"Invariant 4: missing ```strategymd-trades``` block in {tsrc.name}")
            else:
                all_tlines.extend(ln.strip() for ln in tblock.splitlines() if ln.strip())

        if len(all_tlines) != int(card.get("positions", -1)):
            errors.append(
                f"Invariant 4: trade ledger has {len(all_tlines)} lines, card declares positions={card.get('positions')}"
            )
        prev_n = 0
        for ln in all_tlines:
            m = _TRADE_LINE_RE.match(ln)
            if not m:
                errors.append(f"Invariant 5: malformed trade DSL line `{ln[:80]}`")
                break
            cur_n = int(m.group(1))
            if cur_n <= prev_n:
                errors.append(f"Invariant 5: non-monotonic trade index #{cur_n} after #{prev_n}")
                break
            prev_n = cur_n

    # 6 & 8. L4 JSON artifacts parse cleanly & net_pnl reconciles with forensics.json
    fj = root / "forensics.json"
    sj = root / "strategy_spec.json"
    if not fj.exists() or not sj.exists():
        errors.append("Invariant 8: missing forensics.json or strategy_spec.json")
    else:
        try:
            fdata = json.loads(fj.read_text(encoding="utf-8"))
            json.loads(sj.read_text(encoding="utf-8"))
            hl_pnl = float(fdata["forensics"]["headline"]["net_pnl_usd"])
            card_pnl = float((card.get("metrics") or {}).get("net_pnl_usd", 0.0))
            if abs(hl_pnl - card_pnl) > 0.05:
                errors.append(f"Invariant 6: PnL mismatch card={card_pnl} vs forensics.json={hl_pnl}")
        except Exception as exc:
            errors.append(f"Invariant 8: invalid JSON artifact ({exc})")

    # 7. Position dossiers have observed & inferred separation
    pdir = sdir / "positions"
    if pdir.exists():
        for pm in sorted(pdir.glob("*.md")):
            try:
                m, _ = _parse_frontmatter(pm)
                if m.get("part") != "position" or "observed" not in m or "inferred" not in m:
                    errors.append(f"Invariant 7: position dossier {pm.name} missing observed/inferred split")
            except Exception as exc:
                errors.append(f"Invariant 7: {exc}")

    # 9. Epistemic integrity on Discretionary Reject Gate
    if (card.get("botness") or {}).get("verdict") == "DISCRETIONARY_NO_BOT_FINGERPRINT":
        if (card.get("inferred") or {}).get("primary_archetype") != "discretionary_or_unobservable":
            errors.append("Invariant 9: discretionary verdict must map to primary_archetype='discretionary_or_unobservable'")

    # 10. Non-empty compliance disclaimer
    if not str(card.get("disclaimer") or "").strip():
        errors.append("Invariant 10: empty compliance disclaimer")

    return {
        "ok": len(errors) == 0,
        "checks_total": 10,
        "errors": errors,
    }
