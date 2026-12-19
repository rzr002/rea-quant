# `STRATEGY.md` v1 Layered Protocol (`strategymd: 1`)

Modeled on `VIDEO.md` (`ReaVideoLab/videomd`) for progressive disclosure and token-budgeted reading:

## Layers
- **L0 Card (`STRATEGY.md` YAML frontmatter, ~200–350 tokens)**: Identity, `source_sha256`, window, `positions`, `fills`, observed `metrics`, `botness`, `inferred` archetype mix, `observability`, `open_questions`, `disclaimer`.
- **L1 Executive Map (`STRATEGY.md` body, ~1k–1.5k tokens)**: Top-line verdict, observed vs. unresolved boundaries, and `strategymd-map` (`path | tokens | about`).
- **L2 Domain Modules (`strategy/*.md`, ~600–1.8k tokens each)**:
  - `strategy/forensics.md` — Capped reconciliation summary, Drawdown Honesty, bot fingerprints, clock/waves/lattice/sizing/TWAP/sibling sync, markout table, tail MAE.
  - `strategy/archetype.md` — Multi-family archetype~ probability breakdown, structural regime shifts & sub-sleeve segmentation.
  - `strategy/edge.md` — 4-way edge decomposition (`Entry × Exit × Sizing × Beta/Carry`), prediction calibration & Kill-Switches.
  - `strategy/entry.md` — Globally time-sorted Purged-CV observability ceiling + causal entry hypothesis tournament.
  - `strategy/exit_risk.md` — Purged holdout exit tournament (`H1`–`H7`, incl. causal EMA20 & ATR trail) + Stop-Loss basis + **Faithful vs. Hardened** dual specs.
  - `strategy/replicate.md` — Matched-subset copy-decay curve, Trial Ledger / HAC-DSR & Lockbox readiness.
  - **Position Ledger**:
    - `<= 200` positions: single `strategy/trades.md` (`strategymd-trades` line DSL).
    - `> 200` positions: compact `strategy/campaigns.md` monthly rollup + sharded `strategy/trades/01.md..NN.md` (`<= 200` positions/shard, globally monotonic `#001..#NNNN`).
- **L3 Position Dossiers (`strategy/positions/<NNN>.md`, ~450 tokens/file)**: Only for flagged/outlier/top benchmark positions.
- **L4 Machine Artifacts**: `forensics.json`, `trial_ledger.jsonl`, `strategy_spec.json`, `report.html`, `share-card.svg`.

## Epistemic Syntax Rule
- Keys **without** `~` are deterministic measurements (Ledger Mode) or explicitly stated source rules (Spec/Text Mode).
- Keys **ending with** `~` (`archetype~`, `setup~`, `anchor~`, `exit_rule~`, `attribution~`, `inferred_params~`) are probabilistic inferences or assumed missing parameters and must be marked explicitly.
- **Ledger wins**: in Ledger Mode, observed execution data always overrides inferences.

---

## Spec/Text Mode (`source_mode: "text_spec"`, `v0.6.0–v0.7.0`)

For strategies described in text, videos, or papers with **no trade fills/ledger**:
- **Frontmatter Card (`STRATEGY.md`)**: `strategymd: 1`, `source_mode: text_spec`, `name`, `source` (`title`, `source_type`, `author_or_channel`, `url`, `source_file`), `feasibility` (`tier`, `traffic_light`, `barrier_codes`, `requires_user_confirmation`), `inferred` (`primary_archetype`, `timeframe`, `universe_symbols`), `claimed_performance`, `open_questions`, `disclaimer`.
- **Strict Feasibility & Parameter Contract (`v0.7.0`)**:
  - `write_text_spec_package` / `rea-quant render-spec` **refuses** specs missing `feasibility` (never silently defaults to `GREEN`), validates `kernel_params` against `ALLOWED_KERNEL_PARAM_KEYS`, and forbids classifying tool-only gaps (`UNSUPPORTED_KERNEL_PRIMITIVE`) alone as `RED` (`HIGH_INSTITUTIONAL_BARRIER`).
- **Mandatory Body Provenance Split**:
  1. **Explicit Rules (From Source)** — rules stated verbatim/mathematically in the source text.
  2. **Inferred Parameters (`~` Filled Assumptions)** — missing parameters/defaults explicitly marked with `~` (e.g., `init_sl_pct~`, `slippage_bps~`).
  3. **Claimed Performance (Source Disclosure)** — original claimed window, ROI/CAGR, Sharpe, MDD, WR, and fee assumptions (or explicitly marked `Unclaimed`).
  4. **Explicitly Unresolved Gaps** — rules or data feeds omitted/unobservable in the source.
  5. **Faithful vs. Hardened Dual Spec** (for `GREEN`/`YELLOW`) OR **STOP Gate Verdict** (for `RED`/`BLACK`).
- **Deterministic Rendering, Conformance & Visual-First HTML Delivery (`v0.7.0`)**:
  - `rea-quant render-spec <strategy_spec.json> -o <out_dir>` generates `STRATEGY.md`, normalized `strategy_spec.json`, runs `rea-quant check`, and auto-renders zero-CDN offline `report.html` (showing honest Stop-Gate cards for `RED`/`BLACK` with zero fake equity curves).
  - `rea-quant report <dir> [--leaderboard] [--rf-pct 4.0] [--open]` renders single-strategy `report.html` (editorial light default + dark terminal toggle, HiDPI interactive equity/drawdown charts, BTC overlay, SHA-256 lockbox divider, `>=45d` quarterly heatmap, columnar zero-truncation searchable trade tape) OR batch `leaderboard.html` (conversion funnel, batch HAC-DSR banner, DEV vs Virgin symlog quadrant scatter, filterable sortable table, and slide-out preview drawer).
  - `rea-quant check <dir>` enforces 8 Text Mode invariants (including `BLACK -> primary_archetype == "discretionary_or_unobservable"`, non-empty `barrier_codes`, `UNSUPPORTED_KERNEL_PRIMITIVE` separated from `RED`, `ALLOWED_KERNEL_PARAM_KEYS`, and zero-`eval()` filter whitelist), while keeping all 10 Ledger Mode invariants 100% unchanged.
