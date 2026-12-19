# AGENTS.md — `rea-quant`

This repository implements **`rea-quant`** (*Reverse Engineer Any Quant Strategy*), a CLI-first quantitative strategy reverse-engineering toolkit and cross-platform Agent Skill.

## Agent Instructions
- Read `skills/rea-quant/SKILL.md` before reverse-engineering any strategy ledger, copy-trade portfolio, or on-chain wallet.
- Always run deterministic local CLI measurements (`rea-quant dissect ...`) **before** narrating rules or claiming strategy formulas.
- Never fabricate strategy mechanisms: strictly separate `observed` facts, `~inferred` hypotheses (with probabilities/runner-ups), and `unresolved` gaps.
- Reject non-systematic/discretionary accounts honestly when the **Bot-ness Gate** or **Observability Ceiling** fails.
- Never bypass the Trial Ledger (`trial_ledger.jsonl`) or reuse a spent SHA-256 Virgin Lockbox.
