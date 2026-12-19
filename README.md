<p align="center">
  <img src="docs/assets/hero-banner.png" alt="rea-quant v0.7.0 — Reverse-Engineer & Causally Audit Any Quant Strategy" width="100%"/>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_ZH.md">简体中文</a>
</p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-v0.7.0-0F766E?style=flat-square"/>
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-18181B?style=flat-square"/>
  <img alt="Python" src="https://img.shields.io/badge/python-%E2%89%A53.10-1D4ED8?style=flat-square"/>
  <img alt="Tests" src="https://img.shields.io/badge/pytest-117%20passing-0F766E?style=flat-square"/>
  <img alt="Dashboards" src="https://img.shields.io/badge/dashboards-zero--CDN%20offline%20HTML-D97706?style=flat-square"/>
</p>

---

# `rea-quant` — Reverse Engineer Any Quant Strategy

> *Every AI tool has a `SKILL.md`. Every systematic trading strategy deserves a **`STRATEGY.md`** + a zero-CDN offline **`report.html` / `leaderboard.html`**.*

**`rea-quant`** is an open-source CLI and **AI Agent Skill** that turns **live trading ledgers** (copy-trade portfolios, on-chain wallets, exchange CSVs) OR **public strategy descriptions** (videos, papers, blogs) into deterministic, leak-free specifications and interactive visual audit reports — **without hallucinating rules or faking backtests**.

### Why `rea-quant` Exists

Most AI-assisted strategy analysis fails in one of three ways:
1. **Hallucinating formulas** from headline PnL screenshots or vague discretionary charts.
2. **Silent lookahead & fee omission** — evaluating entries on close prices with zero fees, zero slippage, zero 8h funding, and zero warmup isolation.
3. **Multiple-testing self-deception** — screening dozens of strategies on a short sample and celebrating a lucky outlier without locking parameters behind a blind holdout.

`rea-quant` replaces guesswork with a deterministic **REA Epistemic Pipeline**: measure first, separate **Observed / Explicit** rules from **`~Inferred`** assumptions, stop honestly on unobservable strategies, and seal every claim behind a **SHA-256 Virgin Lockbox** and **Batch HAC-DSR**.

---

## Visual Tour (100% Synthetic Demo Data)

> All screenshots below are rendered directly by `rea-quant v0.7.0` on pure synthetic fixtures — zero external CDNs, double-click opens offline in any browser, with Light/Dark themes and clickable `?` plain-language popovers.

### 1. Single-Strategy Interactive Audit (`report.html`)
Proportional **Visual Timeline Strip** (`Warmup` → `Historical DEV` ┃ `SHA-256 Lock` ┃ `Blind Holdout`), 3×2 Rf-excess KPI cards with clickable `?` popovers, **Claimed vs. Replicated** verification table, two-zone Equity + Underwater Drawdown chart with BTC benchmark overlay, quarterly heatmap, and 4,000+ trade zero-truncation searchable tape.

<p align="center">
  <img src="docs/assets/demo-report-light.png" alt="rea-quant single-strategy interactive HTML report" width="98%"/>
</p>

### 2. Multi-Strategy Batch Screening Dashboard (`leaderboard.html`)
Screen dozens or hundreds of strategies in one offline page: conversion funnel, correlation-adjusted **Batch Multiple-Testing Guard (`N_raw` / `N_eff_corr` / `SR*`)**, interactive symlog **DEV vs. Blind Holdout** quadrant scatter, filterable table, and right slide-out preview drawers with two-zone mini equity curves.

<p align="center">
  <img src="docs/assets/demo-leaderboard.png" alt="rea-quant batch screening leaderboard dashboard" width="98%"/>
</p>

### 3. Honest 4-Color Stop Gate — Never Faking Unobservable Curves (Dark Mode)
When a strategy requires options IV surfaces, L2 maker queue priority, cross-venue latency, or subjective hand-drawn zones, `rea-quant` flags `RED` / `BLACK` and renders an explicit Stop-Gate card with exact `barrier_codes` — **never fabricating a fake OHLCV backtest**.

<p align="center">
  <img src="docs/assets/demo-stop-gate-dark.png" alt="rea-quant honest RED stop-gate card in dark mode" width="98%"/>
</p>

---

## Architecture & Two Native Modes

```mermaid
flowchart LR
    A["Live Ledger / Wallet<br/>(Binance · OKX · Hyperliquid · Polymarket · CSV)"] -->|dissect| C["4-Color Feasibility Gate<br/>GREEN · YELLOW · RED · BLACK"]
    B["Text / Video / Paper Spec<br/>(source_mode: text_spec)"] -->|render-spec| C
    C -->|RED / BLACK| S["Honest Stop-Gate<br/>STRATEGY.md + report.html<br/>(Zero Fake Curves)"]
    C -->|GREEN / YELLOW| D["Causal DEV Replication<br/>next_bar_strict · stop-first<br/>Warmup Pre-Roll · Rf=4%"]
    D -->|lockbox freeze| L["SHA-256 Virgin Lockbox<br/>Pins spec + mode + exec_tf<br/>Adaptive MDD Cap (-12%..-30%)"]
    L -->|VIRGIN_LOCKBOX| E["3-State Lockbox Eval<br/>PASS · INCONCLUSIVE · FAIL<br/>+ Batch HAC-DSR"]
    E -->|report| O["Deliverables<br/>STRATEGY.md (AI)<br/>report.html + leaderboard.html (Human)"]
```

| Capability | Ledger Mode (`source_mode: "ledger"`) | Spec / Text Mode (`source_mode: "text_spec"`) |
| :--- | :--- | :--- |
| **Input** | Copy-trade portfolios, on-chain wallets, broker fill CSVs | Clear strategy rules from videos, papers, blogs, or code |
| **Forensics & Provenance** | Bot-ness fingerprint, order-to-position VWAP, 4-way edge decomposition, BIC era breaks | Explicit Rules vs. `~Inferred` Params vs. Unresolved Gaps + **Claimed vs. Replicated** |
| **Execution Kernels** | 5 causal kernels (`asymmetric_cta`, `cross_sectional_rotational`, `passive_wick_ladder`, `pairs_spread`, `funding_carry`) | Same 5 causal kernels + `adx_14`, `atr_tp_mult`, independent `donchian_exit`, pure-short XS (`top_k_long=0`), optional real `spot/` basis |
| **Anti-Overfitting** | Unified `fcntl`-locked `trial_ledger.jsonl`, Lo (2002) HAC-DSR, 4-tier horizon sizing, 3-state SHA-256 Virgin Lockbox | Same + `rea-quant batch-dsr` correlation-adjusted multiple-testing hurdle |
| **Outputs** | `STRATEGY.md`, `strategy/*.md`, `report.html`, `share-card.svg` | `STRATEGY.md`, `report.html`, `leaderboard.html`, `batch_dsr.json` |

---

## Install as an AI Agent Skill (Recommended)

Use `rea-quant` directly inside your coding / research agent:

- **Claude Code**:
  ```bash
  claude plugin marketplace add rzr002/rea-quant
  claude plugin install rea-quant@rea-quant
  ```
- **Codex**:
  ```bash
  codex plugin marketplace add rzr002/rea-quant
  codex plugin add rea-quant@rea-quant
  ```
- **Antigravity / OpenClaw / `skills.sh`**:
  ```bash
  npx skills add rzr002/rea-quant
  ```
- **Local Installer Script**:
  ```bash
  git clone https://github.com/rzr002/rea-quant.git
  cd rea-quant
  bash scripts/install_skill.sh
  ```

---

## 30-Second CLI Quick Start (Zero API Keys)

```bash
git clone https://github.com/rzr002/rea-quant.git
cd rea-quant
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. Run 4 synthetic ground-truth strategy archetypes offline -> STRATEGY.md + report.html
rea-quant demo --archetype all -o out/demo

# 2. Verify all 117 unit tests pass
pytest -q
```

### Workflow A — Reverse-Engineer a Live Wallet / Copy-Trade Ledger

```bash
# Fetch public execution history (no API keys required)
rea-quant fetch --venue hyperliquid --target 0x... -o data/hl_wallet
rea-quant fetch-market data/hl_wallet --tf 1m --universe-mode venue_top_liquid --context-tfs 1h,4h,1d --include-mark-price --include-funding --cutoff-utc 2025-12-01T00:00:00Z

# Dissect -> Causal DEV -> SHA-256 Freeze -> Blind Virgin Eval -> Interactive Report
rea-quant dissect data/hl_wallet -o out/hl_wallet --name hl-wallet --market-dir data/hl_wallet/market
rea-quant replicate out/hl_wallet --market-dir data/hl_wallet/market --mode auto --rf-annual-pct 4.0 -o out/hl_wallet/rep_dev --eval-tag DEV
rea-quant lockbox freeze out/hl_wallet --virgin-start-utc 2025-12-01T00:00:00Z
rea-quant replicate out/hl_wallet --market-dir data/hl_virgin_mkt --since 2025-12-01T00:00:00Z --eval-tag VIRGIN_LOCKBOX -o out/hl_wallet/rep_virgin
rea-quant lockbox eval out/hl_wallet --from-report out/hl_wallet/rep_virgin/replication_report.json
rea-quant report out/hl_wallet
```

### Workflow B — Audit a Strategy from a Video, Paper, or Text Spec

```bash
# 1. Render normative STRATEGY.md + report.html from strategy_spec.json
rea-quant render-spec out/my_strat/strategy_spec.json -o out/my_strat
rea-quant check out/my_strat

# 2. Fetch standalone OHLCV + Funding (+ optional Spot for honest funding-carry basis)
rea-quant fetch-market --symbols BTCUSDT,ETHUSDT --since 2022-01-01T00:00:00Z --until 2026-06-01T00:00:00Z --pre-window-days 210 --tf 1d --include-funding --skip-existing -o data/mkt

# 3. Causal DEV -> Freeze -> Blind Virgin -> 3-State Verdict
rea-quant replicate out/my_strat --market-dir data/mkt --exec-tf 1d --mode auto --eval-tag DEV -o out/my_strat/rep_dev
rea-quant lockbox freeze out/my_strat --virgin-start-utc 2025-06-01T00:00:00Z
rea-quant replicate out/my_strat --market-dir data/mkt --since 2025-06-01T00:00:00Z --eval-tag VIRGIN_LOCKBOX -o out/my_strat/rep_virgin
rea-quant lockbox eval out/my_strat --from-report out/my_strat/rep_virgin/replication_report.json

# 4. Batch screening across many strategies: correlation-adjusted DSR + leaderboard.html
rea-quant batch-dsr out/my_batch --split dev --rf-annual-pct 4.0
rea-quant report out/my_batch --leaderboard --rf-pct 4.0
```

---

## Core Epistemic & Statistical Guarantees (`v0.7.0`)

- **Strict Causality**: All entry/exit indicators are lagged (`shift(1)`), fills execute at `next_bar_strict` open, and intrabar stop-loss always wins before take-profit (`stop-first`).
- **Warmup Pre-Roll Isolation**: `compute_required_warmup_bars()` determines exact indicator warmup; initial warmup rows are tagged `is_warmup` and excluded from CAGR/Sharpe/DSR/quarterly calculations.
- **`Rf = 4.0%` Excess-Return Discipline**: Every strategy is evaluated on excess CAGR, excess Sharpe, log-excess Sharpe (catching arithmetic-vs-geometric variance-drag illusions), and excess Calmar against a 4% annual risk-free hurdle.
- **3-State Scale-Aware Virgin Lockbox**: Adaptive intraday MDD cap (`-12%..-30%`) calibrated from DEV volatility; insufficient trade counts, cash-protected regimes, or proxy-only basis carry evaluate to `INCONCLUSIVE` / `INCONCLUSIVE_BASIS_PROXY` instead of false `PASS` or false `FAIL`.
- **Tamper & Typo Guards**: `lockbox freeze` pins `spec_sha256`, `mode`, and `exec_tf`; `lockbox eval --from-report` verifies `VIRGIN_LOCKBOX` tags and rejects positive MDD values; `ALLOWED_KERNEL_PARAM_KEYS` rejects misspelled parameters at spec time.

---

## Disclaimer & License

> **Notice:** `rea-quant` is strictly for historical quantitative forensics, backtesting verification, and software engineering research. It is **not** financial advice, **not** a live trading or copy-trading bot, and has **no official token**.

Licensed under **Apache-2.0** — see [LICENSE](LICENSE).
