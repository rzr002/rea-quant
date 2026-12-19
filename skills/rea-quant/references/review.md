# Review & Non-Destructive Fusion Protocol (`review` → `apply-review`)

1. Run `rea-quant review <out_dir>` after `dissect`.
2. The CLI scans `forensics.json` for high-leverage ambiguities:
   - Non-zero order-to-position entry/exit quantity residuals (zero-gap noise filtered out)
   - Data-completeness warnings (truncated pagination, `>=50%` position-only uncovered export, `NO_OHLCV_DATA`, bot-ness vs. observability/API-tag contradiction, mid-position truncated books, venue PnL / v2 checksum drift)
   - Tail underwater winners (`MAE > 20%`) with unknown stop/liquidation settings
   - Disputed archetype classification (top-2 gap < 0.15)
   - Unresolved exit triggers where top tournament rules score poorly
   - Triggered Kill-Switches
3. It writes `review_tasks.json` and a blank `review_answers.json`.
4. The Agent (or human quant) inspects the cited `strategy/positions/<NNN>.md` dossiers or external venue context and fills `review_answers.json` (`resolution`, `confidence`, `evidence`, `notes`).
5. Run `rea-quant apply-review <out_dir> --by <reviewer>`:
   - Updates **only** `review_fusion`, `inferred.readers`, and `open_questions` in `forensics.json` and `STRATEGY.md`, appending reviewer provenance (`readers: [tools, <reviewer>]`).
   - **Never mutates `observed.*` metrics**, raw fills, or `trial_ledger.jsonl`.
   - Validates all 10 conformance invariants via `rea-quant check`.
