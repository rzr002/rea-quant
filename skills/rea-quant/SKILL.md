---
name: rea-quant
description: >-
  Reverse-engineer any systematic or quantitative trading strategy from public copy-trade
  portfolios (Binance/OKX/Bybit), on-chain wallets (Hyperliquid, Polymarket), exchange/broker
  fill CSVs, OR clear text/video/paper rule specs (`source_mode: text_spec`) into layered
  STRATEGY.md specs, Faithful/Hardened blueprints, causal replications, and offline report.html /
  leaderboard.html dashboards. Use whenever the user asks to reverse-engineer a quant bot, dissect
  fills/wallets, audit/verify a YouTube/paper/text trading strategy, or says "逆向量化策略",
  "拆解交割单", "复现带单策略", "验证策略文本", "rea-quant", or "STRATEGY.md".
license: Apache-2.0
compatibility: Python >=3.10 (uvx/pip). Offline dissection, text-spec verification, replication, reporting, and demo need zero API keys.
metadata:
  author: quant-leo
  version: "0.7.0"
  format: strategymd/1
---

# `rea-quant` — Reverse Engineer Any Quant Strategy (`v0.7.0`)

Follow the **REA Epistemic Discipline**: measure deterministically first, separate observed/explicit facts from inferred hypotheses (`~`), reject discretionary/unobservable strategies honestly, and lock every replication claim behind an Rf-adjusted trial ledger and SHA-256 Virgin Lockbox.

Two native modes share the same 4-color feasibility gate, causal `replicate` engine (`--mode auto`, `--rf-annual-pct 4.0`, Warmup Pre-Roll), HAC-DSR `TrialLedger`, 3-state SHA-256 Virgin Lockbox, and zero-CDN offline HTML delivery:
- **Ledger Mode (`source_mode: "ledger"`, default)**: `fetch` -> `dissect` -> `replicate` -> `diagnose-gap` -> `lockbox` -> `report`.
- **Spec/Text Mode (`source_mode: "text_spec"`)**: `render-spec` -> `check` -> `fetch-market --symbols` -> `replicate` -> `lockbox` -> `report` (with **Claimed vs. Replicated** audit).

## Core Rules (Non-Negotiable)

1. **Visual-First Delivery Iron Law (可视化优先交付铁律)**:
   - Every completed single-strategy audit MUST generate and deliver `report.html` (auto-refreshed by `render-spec` / `replicate` / `lockbox eval` or via `rea-quant report <dir>`).
   - Every batch screening audit MUST run `rea-quant batch-dsr <root> --split dev` and `rea-quant report <root> --leaderboard` to deliver `leaderboard.html` + all child `report.html` files.
   - **Never dump long walls of raw metrics/tables into chat**: reply ONLY with a concise executive verdict (feasibility light, key Excess CAGR / Excess Sharpe / Peak Intraday MDD / 3-state Lockbox verdict) plus clickable `file://` links to `report.html` / `leaderboard.html` and `STRATEGY.md`.
2. **Deterministic Verification Before Narration**: Run `dissect` (Ledger) or write explicit `strategy_spec.json` + `render-spec` (Text) before simulating. `write_text_spec_package` refuses missing `feasibility` (no silent `GREEN` default) and rejects misspelled `kernel_params` (`ALLOWED_KERNEL_PARAM_KEYS`).
3. **4-Color Feasibility & Honest Stop Gate**:
   - **`GREEN` (`LOW_RETAIL_VIABLE`)**: Bar-level OHLCV (+ funding/spot) -> proceed to `replicate`.
   - **`YELLOW` (`MEDIUM_NEEDS_TICK_DATA`)**: **PAUSE & ASK USER** with exact barrier (`SUB_MINUTE_LATENCY_BARRIER`, `COARSE_BAR_RESOLUTION_MISMATCH`, `MISSING_REQUIRED_DATA`, or tool-primitive boundary `UNSUPPORTED_KERNEL_PRIMITIVE`).
   - **`RED` (`HIGH_INSTITUTIONAL_BARRIER`)**: **STOP** (`L2_QUEUE_PRIORITY_MAKER_BARRIER`, `OPTIONS_SURFACE_DATA_BARRIER`, `VIP_REBATE_DEPENDENCY_BARRIER`, `EXTERNAL_FEED_BARRIER`). Never put `UNSUPPORTED_KERNEL_PRIMITIVE` alone in `RED`. Render an honest Stop-Gate `report.html` — never fabricate fake equity curves.
   - **`BLACK` (`REJECTED_DISCRETIONARY`)**: **STOP** (`discretionary_or_unobservable`).
4. **Warmup Isolation, Rf=4% & 3-State Virgin Lockbox** (`references/lockbox.md`):
   - Pre-roll `compute_required_warmup_bars` before `--since` (`WARMUP_EATS_EVAL_WINDOW` if short; `is_warmup` excluded from CAGR/Sharpe/DSR; quarterly stability requires `>=45` valid days).
   - Judge every strategy against `--rf-annual-pct 4.0` (`excess_cagr_pct`, `sharpe_excess_ann`, `sharpe_log_excess_ann`, `calmar_excess`, `closed_roundtrips`, `exposure_pct`); honor 4-tier DEV/Virgin frequency splits, adaptive MDD cap (`-12%..-30%`), and 3-state `lockbox eval --from-report` (`PASS` / `INCONCLUSIVE` / `INCONCLUSIVE_BASIS_PROXY` / `FAIL`; positive MDD rejected).
5. **Epistemic Gates (Ledger Mode)**: Disable underpowered sleeves in `Hardened`; enforce `SUB_BAR_EXECUTION_BLIND_SPOT`; use `--universe-mode venue_top_liquid --cutoff-utc <ISO>` before XS replication; never run `diagnose-gap` across `virgin_start_ts_ms` or refit on `SPENT_DIAGNOSTIC`.

---

## Workflow A: Ledger Mode (`source_mode: "ledger"`)

1. **Acquire Ledger & Market Context** (`references/connectors.md`):
   ```bash
   rea-quant fetch --venue <binance-copy|okx-copy|hyperliquid|polymarket> --target <id_or_addr> -o data/<slug>
   rea-quant fetch-market data/<slug> --tf 1m --universe-mode venue_top_liquid --context-tfs 1h,4h,1d --include-mark-price --include-funding --cutoff-utc <ISO>
   ```
2. **Dissect & Read Progressively** (`references/protocol.md`):
   ```bash
   rea-quant dissect <input_path> -o out/<slug> --name <slug> [--market-dir <dir>] [--era auto-post-break] [--since <ISO>] [--until <ISO>]
   ```
   Read `STRATEGY.md` -> needed `strategy/*.md` -> flagged `strategy/positions/<NNN>.md` (never dump `forensics.json`).
3. **DEV Replicate -> Gap Diagnosis -> Virgin Lockbox -> Report** (`references/replicate.md`, `references/lockbox.md`):
   ```bash
   rea-quant replicate out/<slug> --market-dir <mkt_dir> --mode auto --rf-annual-pct 4.0 -o out/<slug>/rep_dev --eval-tag DEV
   rea-quant diagnose-gap out/<slug> --market-dir <mkt_dir> --sim out/<slug>/rep_dev --dev-end <DEV_END_ISO> -o out/<slug>/gap
   rea-quant check out/<slug>
   rea-quant lockbox freeze out/<slug> --virgin-start-utc <ISO>
   rea-quant replicate out/<slug> --market-dir <virgin_mkt> --since <ISO> --eval-tag VIRGIN_LOCKBOX -o out/<slug>/rep_virgin
   rea-quant lockbox eval out/<slug> --from-report out/<slug>/rep_virgin/replication_report.json
   rea-quant report out/<slug>
   ```

## Workflow B: Spec/Text Mode (`source_mode: "text_spec"`)

1. **4-Color Feasibility Triage**: Emit explicit `strategy_spec.json` (`source_mode: "text_spec"`, `feasibility`, `rule_provenance`, `claimed_performance`, `archetype`, `kernel_params`, `faithful_spec`, `hardened_spec`). For `RED`/`BLACK`, run `render-spec` (auto-generates honest Stop-Gate `report.html`) and **STOP**.
2. **Fetch Standalone OHLCV (+ optional Spot/Funding) & Validate**:
   ```bash
   rea-quant render-spec out/<slug>/strategy_spec.json -o out/<slug>
   rea-quant check out/<slug>
   rea-quant fetch-market --symbols BTCUSDT,ETHUSDT --since <ISO> --until <ISO> --pre-window-days 210 --tf 1d --include-funding [--include-spot] --skip-existing -o data/mkt
   ```
3. **Causal DEV -> Freeze -> Virgin Lockbox -> Visual Report** (kernels: `asymmetric_cta` incl. `adx_14`/`atr_tp_mult`/`donchian_exit`, `cross_sectional_rotational` incl. `top_k_long=0` pure short, `passive_wick_ladder`, `pairs_spread`, `funding_carry`):
   ```bash
   rea-quant replicate out/<slug> --market-dir data/mkt --exec-tf <tf> --mode auto --eval-tag DEV -o out/<slug>/rep_dev
   rea-quant lockbox freeze out/<slug> --virgin-start-utc <ISO>
   rea-quant replicate out/<slug> --market-dir data/mkt --since <ISO> --eval-tag VIRGIN_LOCKBOX -o out/<slug>/rep_virgin
   rea-quant lockbox eval out/<slug> --from-report out/<slug>/rep_virgin/replication_report.json
   ```
4. **Batch Audit Aggregation (Multi-Strategy Screening)**:
   ```bash
   rea-quant batch-dsr <audit_root> --split dev --rf-annual-pct 4.0
   rea-quant report <audit_root> --leaderboard --rf-pct 4.0
   ```
5. **Deliver Concisely**: Give a crisp summary (Light, Verdict, DEV/Virgin Excess CAGR & Sharpe, Intraday MDD, HAC-DSR) + direct links to `report.html` / `leaderboard.html` and `STRATEGY.md`.
