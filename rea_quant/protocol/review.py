"""Non-destructive review & fusion loop (`review` -> `review_tasks.json` -> `apply-review`)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def generate_review_tasks(out_dir: str | Path) -> dict[str, Any]:
    """Emit structured review_tasks.json + blank review_answers.json for flagged ambiguities."""
    root = Path(out_dir)
    fj = root / "forensics.json"
    if not fj.exists():
        raise FileNotFoundError(f"Missing {fj}; run `rea-quant dissect` first.")
    data = json.loads(fj.read_text(encoding="utf-8"))

    tasks: list[dict[str, Any]] = []
    forensics = data["forensics"]
    hl = forensics["headline"]
    rec = forensics.get("reconciliation") or {}
    plat = forensics.get("platform_summary") or {}
    botness = data["botness"]
    obs = data.get("observability") or {}
    decomp = data["decomposition"]
    exit_rev = data["exit_reverse"]

    # 1. Partial reconciliation residuals (skip zero-gap noise, surface BOTH entry_gap and exit_gap!)
    emitted_res = 0
    for res in rec.get("residuals", []):
        if emitted_res >= 5:
            break
        e_gap = float(res.get("entry_gap") or 0.0)
        x_gap = float(res.get("exit_gap") or 0.0)
        if abs(e_gap) <= 1e-4 and abs(x_gap) <= 1e-4:
            continue
        gap_desc = []
        if abs(e_gap) > 1e-4:
            gap_desc.append(f"entry gap {e_gap:.4f}")
        if abs(x_gap) > 1e-4:
            gap_desc.append(f"exit gap {x_gap:.4f}")
        tasks.append(
            {
                "task_id": f"reconcile_{res['symbol']}_{len(tasks)+1}",
                "priority": "HIGH",
                "category": "order_reconciliation_gap",
                "question": f"Position {res['symbol']} has an order quantity residual ({', '.join(gap_desc)}). Is this a truncated export window or missing fill?",
                "evidence_ref": "strategy/forensics.md",
            }
        )
        emitted_res += 1

    # 1b. Data-completeness & venue checksum audits (0 orders, truncated fetch, NO_OHLCV_DATA, checksum drift)
    tot_pos = max(1, int(hl.get("total_positions") or 0))
    uncov = int(rec.get("uncovered_positions") or 0)
    if rec.get("orders_truncated"):
        tasks.append(
            {
                "task_id": "data_orders_truncated",
                "priority": "HIGH",
                "category": "data_completeness",
                "question": f"Order pagination was truncated ({rec.get('total_orders')}/{rec.get('orders_expected_total')}). Re-fetch with rate-limit backoff before trusting order-tape metrics.",
                "evidence_ref": "strategy/forensics.md",
            }
        )
    elif uncov >= 5 and (uncov / tot_pos) >= 0.50:
        tasks.append(
            {
                "task_id": "data_position_only_export",
                "priority": "HIGH",
                "category": "data_completeness",
                "question": f"{uncov}/{tot_pos} positions lack order-level fills (position-only export or expired exchange retention). Confirm order availability or rely on position-level wave/clock/fee forensics.",
                "evidence_ref": "strategy/forensics.md",
            }
        )

    if obs.get("verdict") == "NO_OHLCV_DATA" and tot_pos >= 10:
        tasks.append(
            {
                "task_id": "data_missing_ohlcv",
                "priority": "HIGH",
                "category": "data_completeness",
                "question": "OHLCV market bars were not loaded (`NO_OHLCV_DATA`). Run `rea-quant fetch-market` and re-dissect with `--market-dir` before finalizing observability or archetype verdict.",
                "evidence_ref": "strategy/entry.md",
            }
        )

    if botness.get("verdict") == "DISCRETIONARY_NO_BOT_FINGERPRINT" and (
        obs.get("verdict") == "OBSERVABLE" or plat.get("apiKeyTag")
    ):
        tasks.append(
            {
                "task_id": "botness_vs_provenance_conflict",
                "priority": "HIGH",
                "category": "verdict_reconciliation",
                "question": f"Bot-ness rejected as DISCRETIONARY ({botness.get('bot_score')}/100), yet observability={obs.get('verdict')} and apiKeyTag={plat.get('apiKeyTag')}. Inspect missing order tape / market bars before stopping.",
                "evidence_ref": "strategy/forensics.md",
            }
        )

    if int(rec.get("mid_position_truncated_books") or 0) > 0:
        tasks.append(
            {
                "task_id": "mid_position_truncated_books",
                "priority": "HIGH",
                "category": "ledger_truncation",
                "question": f"{rec['mid_position_truncated_books']} symbol book(s) started mid-position (non-zero initial startPosition). Verify pre-window carry exposure.",
                "evidence_ref": "strategy/forensics.md",
            }
        )

    net_pnl_abs = abs(float(hl.get("net_pnl_usd") or 0.0))
    for diff_key, label in (("v2_checksum_diff_usd", "Polymarket v2 position checksum"), ("total_venue_pnl_diff", "Venue realized PnL")):
        dv = rec.get(diff_key)
        if dv is not None and abs(float(dv)) > max(50.0, 0.01 * net_pnl_abs):
            tasks.append(
                {
                    "task_id": f"checksum_{diff_key}",
                    "priority": "HIGH",
                    "category": "pnl_checksum_drift",
                    "question": f"{label} differs from reconstructed PnL by ${float(dv):+,.2f}. Audit fee tokens, unredeemed settlements, or carry-in truncation.",
                    "evidence_ref": "strategy/forensics.md",
                }
            )

    # 2. Tail underwater winners
    for uw in forensics["mae_mfe"].get("top_underwater_winners", [])[:3]:
        tasks.append(
            {
                "task_id": f"tail_mae_{uw['symbol']}_{len(tasks)+1}",
                "priority": "HIGH",
                "category": "underwater_tail_winner",
                "question": f"{uw['symbol']} {uw['direction']} survived {uw['mae_pct']}% adverse MAE (est equity stress {uw['floating_loss_equity_pct']}%) before closing +${uw['net_pnl_usd']}. Was margin added or an off-venue hedge active?",
                "evidence_ref": "strategy/forensics.md",
            }
        )

    # 3. Close archetype runner-up
    mix = list((botness.get("archetype_mix") or {}).items())
    if len(mix) >= 2 and (mix[0][1] - mix[1][1]) < 0.15:
        tasks.append(
            {
                "task_id": "archetype_disambiguation",
                "priority": "MEDIUM",
                "category": "archetype_tie",
                "question": f"Top two archetypes are close: {mix[0][0]} ({mix[0][1]:.1%}) vs {mix[1][0]} ({mix[1][1]:.1%}). Confirm sleeve split or primary mechanism.",
                "evidence_ref": "strategy/archetype.md",
            }
        )

    # 4. Unresolved exit trigger
    if exit_rev.get("status") == "COMPLETED" and not exit_rev.get("exit_trigger_identified"):
        tasks.append(
            {
                "task_id": "exit_trigger_unresolved",
                "priority": "MEDIUM",
                "category": "unresolved_exit",
                "question": "Holdout exit tournament did not exceed 25% joint timing & return hit rate. Inspect flagged dossiers to assess manual intervention or unmodeled microstructure triggers.",
                "evidence_ref": "strategy/exit_risk.md",
            }
        )

    # 5. Kill-switch warnings
    for ks in decomp.get("kill_switches", []):
        tasks.append(
            {
                "task_id": f"killswitch_{ks['code'].lower()}",
                "priority": ks["severity"],
                "category": "kill_switch_review",
                "question": f"Kill-Switch {ks['code']} fired ({ks['evidence']}). Confirm whether Hardened caps or rejection is required.",
                "evidence_ref": "strategy/edge.md",
            }
        )

    tasks_doc = {
        "schema": "rea-quant-review-tasks/1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_count": len(tasks),
        "tasks": tasks,
    }
    blank_answers = {
        "schema": "rea-quant-review-answers/1",
        "answers": [
            {
                "task_id": t["task_id"],
                "resolution": "to_be_confirmed",
                "confidence": 0.5,
                "evidence": "",
                "notes": "",
            }
            for t in tasks
        ],
    }
    (root / "review_tasks.json").write_text(json.dumps(tasks_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    ans_path = root / "review_answers.json"
    if not ans_path.exists():
        ans_path.write_text(json.dumps(blank_answers, indent=2, ensure_ascii=False), encoding="utf-8")
    return tasks_doc


def apply_review_answers(out_dir: str | Path, reviewer: str = "agent") -> dict[str, Any]:
    """Fuse review_answers.json into inferred metadata without EVER mutating observed measurements."""
    root = Path(out_dir)
    fj = root / "forensics.json"
    af = root / "review_answers.json"
    sm = root / "STRATEGY.md"
    if not fj.exists() or not af.exists() or not sm.exists():
        raise FileNotFoundError("Missing forensics.json, review_answers.json, or STRATEGY.md")

    fdata = json.loads(fj.read_text(encoding="utf-8"))
    adata = json.loads(af.read_text(encoding="utf-8"))
    answers = adata.get("answers") or []
    resolved = [a for a in answers if a.get("resolution") not in (None, "", "to_be_confirmed")]

    fdata["review_fusion"] = {
        "reviewed_by": reviewer,
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_answers": len(answers),
        "resolved_count": len(resolved),
        "answers": answers,
    }
    readers = list(fdata.get("readers", ["tools"]))
    if reviewer not in readers:
        readers.append(reviewer)
    fdata["readers"] = readers
    fj.write_text(json.dumps(fdata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    # Update ONLY `inferred.readers` and `open_questions` in STRATEGY.md frontmatter (never observed!)
    text = sm.read_text(encoding="utf-8")
    parts = text.split("\n---\n", 1)
    card = yaml.safe_load(parts[0][4:])
    card["inferred"]["readers"] = readers
    card["open_questions"] = max(0, int(card.get("open_questions", 0)) - len(resolved))
    new_fm = yaml.safe_dump(card, sort_keys=False, allow_unicode=True).strip()
    review_section = f"\n\n## Review Fusion (`{reviewer}`)\n- Resolved `{len(resolved)}/{len(answers)}` review tasks (observed metrics unchanged).\n"
    body = parts[1].split("\n\n## Review Fusion")[0].strip() + review_section
    sm.write_text(f"---\n{new_fm}\n---\n\n{body}\n", encoding="utf-8")

    return fdata["review_fusion"]
