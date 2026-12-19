# Pre-Registered SHA-256 Virgin Lockbox, 4-Tier Split & Anti-Overfitting Protocol (`v0.7.0`)

Every serious quant replication must survive 6 structural gates before being declared `PASS`:

## 1. Unified Append-Only Trial Ledger & Batch Multiple-Testing (`batch-dsr`)
- **Unified Strategy-Root Ledger**: By default, `trial_ledger.jsonl` (+ companion `trial_returns.json`) lives at the **strategy root** (`<pkg_dir>/trial_ledger.jsonl`), protected by an exclusive `fcntl.flock` file lock (`trial_ledger.lock`) for safe concurrent runs. Queries filter strictly by `split` (`dev` vs `virgin_lockbox`) so DEV trials never contaminate Virgin counts and vice versa.
- **Dual-Bound Lo(2002) HAC-DSR & HAC-MinTRL (`Rf = 4.0%`)**: Compute BOTH Bailey & López de Prado (2014) IID DSR and Lo (2002) Newey-West HAC Delta-Method DSR against excess returns `(r - rf_daily)` under two trial-count bounds:
  - Conservative raw bound **`N_raw`** (total logged trials in split).
  - Correlated effective bound **`N_eff_corr`** (Eigenvalue Participation Ratio over aligned `trial_returns.json`, guaranteed `1.0 <= N_eff_corr <= N_raw`).
  - **HAC-Adjusted MinTRL & Min-Trades Guard**: `MinTRL = max(MinTRL_iid, MinTRL_hac)` (using Lo 2002 variance inflation `v_hac = max(v_iid, T * se_hac^2)`), paired with an explicit `closed_roundtrips < min_roundtrips` (`10`) guard.
- **Batch Multiple-Testing (`rea-quant batch-dsr`)**: When screening `M` strategies in `<audit_root>`, always run:
  ```bash
  rea-quant batch-dsr <audit_root> --split dev --rf-annual-pct 4.0
  ```
  Computes batch-level `N_raw`, `N_eff_corr`, annualized null hurdle `SR*`, and per-strategy batch HAC-DSR into `<audit_root>/batch_dsr.json` (surfaced automatically in `leaderboard.html`).

## 2. Four-Tier Strategy Frequency DEV/Virgin Split Rules (Zero Virgin Peeking)
`lockbox freeze` automatically classifies every strategy from spec + DEV telemetry (NEVER peeking at Virgin data!) into 4 frequency tiers and enforces an **adaptive minimum Virgin holdout window** derived strictly from DEV trade rate (`ceil(min_virgin_trades / dev_trades_per_day)`, clamped to `[base_min_virgin_days, 730]`):

| Frequency Tier | Code | Timeframes / Cadence | Min DEV Days | Base Min Virgin Days | Min Virgin Closed RT | Min Virgin Exposure |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 日内高频 Intraday HF | `intraday_hf` | `1m`, `3m`, `5m`, `15m` | `60d` | `30d` | `30` | `5.0%` |
| 波段小时 Swing Hourly | `swing_hourly` | `30m`, `1h`, `2h`, `4h`, `6h`, `12h` | `180d` | `60d` | `15` | `10.0%` |
| 日线周频 Daily/Weekly | `daily_weekly` | `1d` (rebal `< 20` bars) | `365d` | `120d` | `10` | `10.0%` |
| 月频宏观 Monthly/Macro | `monthly_macro` | `1w`, `1M`, or `1d` with `rebal >= 20d` / `tsmom >= 90d` | `1095d` | `365d` | `6` | `15.0%` |

- Always reserve the **most recent chronological window** (`>= virgin_start_utc`) as the primary Virgin Lockbox.
- Pre-roll sufficient warmup bars before `--since` (`compute_required_warmup_bars`); insufficient warmup triggers `WARMUP_EATS_EVAL_WINDOW` and isolates initial bars via `is_warmup=True`.

## 3. Adaptive MDD Calibration & Freeze Anti-Tamper (`schema: rea-quant-lockbox/2`)
```bash
rea-quant lockbox freeze <out_dir> \
  [--spec <out_dir>/strategy_spec.json] \
  [--replication-report <out_dir>/rep_dev/replication_report.json] \
  --virgin-start-utc <ISO8601> \
  [--mode auto|long_only|long_short_neutral|both] \
  [--exec-tf auto|1m|5m|15m|1h|4h|1d] \
  [--universe-top-n <int>] [--rf-annual-pct 4.0]
```
- **Auto-Discovery**: If `--replication-report` is omitted, `lockbox freeze` automatically checks `replication_report.json`, `rep_dev/replication_report.json`, and `replication/replication_report.json`.
- **Adaptive Intraday MDD Budget**: Calibrates `max_intraday_mdd_pct` from DEV volatility and intraday drawdown strictly within **`[-30.0%, -12.0%]`**:
  `budget = min(30.0, max(12.0, 1.25 * |DEV_peak_intraday_mdd|, 0.75 * DEV_ann_vol))` -> `-budget%`.
- **Frozen Parameter Integrity**: Pins `frozen_spec`, `universe_top_n`, resolved `mode`, `exec_tf`, `frequency_tier`, `split_policy`, and `pass_criteria` under SHA-256 (`lockbox_freeze.sha256`). Under `--eval-tag VIRGIN_LOCKBOX`, omitting `--mode`/`--exec-tf`/`--universe-top-n` auto-applies frozen values; passing conflicting flags hard-exits `code 2`.
- **Pre-Freeze Governance Blocks (Exit Code `2`)**:
  - `FREEZE_DISABLED_SLEEVE_OVERRIDE` (re-enabling `LOW_CONFIDENCE_DISABLED_IN_HARDENED` sleeve in `Hardened`).
  - DEV `headline.roi_pct <= 0.0%`, `dsr.underpowered_track_record == True`, `DEV effective_eval_days < recommended_min_dev_days` (`DEV_WINDOW_SHORTER_THAN_TIER_MIN`), or `positive_quarters_ratio < 0.60` (complete `>=45d` quarters only).
  - `microstructure_spread_capture_unreplicable == True`, or `RED` (`HIGH_INSTITUTIONAL_BARRIER`) / `BLACK` (`REJECTED_DISCRETIONARY`) feasibility (requires `--force-override-governance`). Tool-only gaps (`UNSUPPORTED_KERNEL_PRIMITIVE`) are separated from institutional `RED` barriers.
- **Virgin Barrier**: Registering `--virgin-start-utc` blocks `rea-quant diagnose-gap` whenever `dev_end >= virgin_start_ts_ms` (exit code `2`, zero files written).

## 4. Strict `next_bar_strict` Execution & Three-State Lockbox Evaluation
```bash
rea-quant replicate <out_dir> --market-dir <virgin_mkt> --since <ISO8601> --eval-tag VIRGIN_LOCKBOX -o <out_dir>/rep_virgin
rea-quant lockbox eval <out_dir> --from-report <out_dir>/rep_virgin/replication_report.json
```
- **`--from-report` Direct Verification**: Reads all holdout metrics automatically and enforces `eval_tag == "VIRGIN_LOCKBOX"` AND exact `lockbox_freeze_sha256` match.
- **Strict Non-Positive MDD Guard**: `max_drawdown_pct` MUST be finite and `<= 0.0` (passing positive numbers like `--mdd 8.5` raises a hard error, closing the positive-MDD bypass bug).
- **Three-State Verdict Logic** (writes `.lockbox_unsealed.lock` & `lockbox_result.json`, auto-refreshes `report.html`):
  1. **`FAIL`**: Peak intraday MDD breaches adaptive `max_intraday_mdd_pct` OR catastrophic loss (`ROI <= -5.0%`) OR (with sufficient sample) fails `ROI > 0%`, `Excess CAGR > 0%`, `Excess Sharpe >= 0.5`, or `Calmar(excess) >= 0.25`.
  2. **`INCONCLUSIVE`**: No catastrophic loss / MDD breach, but insufficient Virgin sample (`effective_eval_days < min_holdout_calendar_days`, OR `exposure_pct < min_exposure_pct`, OR for non-carry kernels `closed_roundtrips < target_min_virgin_trades`, e.g., cash-regime sit-out or 1–2 trades). Continuous `funding_carry` legs evaluate sample sufficiency on holdout duration & exposure rather than round-trip churn.
  3. **`INCONCLUSIVE_BASIS_PROXY`**: `funding_carry` meets all performance/sample thresholds, but ran without separate Spot OHLC (`SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED`).
  4. **`PASS`**: All return, excess-Sharpe, excess-Calmar, adaptive MDD, sample size, and data-integrity checks pass simultaneously.
- Spent lockboxes cannot be re-evaluated or refit (`SPENT_DIAGNOSTIC` prohibits rule suggestions).
