# Closed-Loop Causal Replication & Dev-Only Gap Diagnosis (`v0.7.0`)

`rea-quant` closes the loop from deterministic forensics (Ledger Mode) OR structured text/video/paper rule extraction (Spec/Text Mode, `source_mode: "text_spec"`) to causal out-of-sample replication, warmup isolation, Rf-excess accounting, and structured error diagnosis without leaking holdout data or introducing lookahead.

## 1. `rea-quant replicate` — Single Frozen-Spec Multi-Kernel Causal Engine

```bash
rea-quant replicate <spec_or_pkg_dir> \
  --market-dir <market_dir> \
  [-o <out_dir>] \
  [--ledger <ledger_dir>] \
  [--kernel auto|passive_wick_ladder|cross_sectional_rotational|asymmetric_cta|pairs_spread|funding_carry] \
  [--spec-variant hardened|faithful] \
  [--timing next_bar_strict|close_confirmed] \
  [--mode auto|long_only|long_short_neutral|both] \
  [--exec-tf auto|1m|5m|15m|1h|4h|1d] \
  [--since <ISO8601|epoch_ms>] [--until <ISO8601|epoch_ms>] \
  [--universe-top-n 80] \
  [--maker-fee-bps 2.0] [--taker-fee-bps 5.0] [--slippage-bps 5.0] \
  [--rf-annual-pct 4.0] \
  [--allow-zero-cost-debug] \
  [--ablate-components] \
  [--risk-audit] \
  [--eval-tag DEV|SPENT_DIAGNOSTIC|VIRGIN_LOCKBOX] \
  [--trial-ledger <path>]
```

### v0.7.0 Statistical & Accounting Invariants
- **Deterministic Warmup Pre-Roll (`compute_required_warmup_bars`)**: Automatically derives minimum required warmup bars from SMA200/EMA/TSMOM/OLS/Donchian/ADX/filters/cash-regime rules. Validates actual pre-`--since` bars; shortfall emits `WARMUP_EATS_EVAL_WINDOW` and flags initial deficit days `is_warmup=True` in `daily_mtm_equity.csv`. `CAGR`, `Sharpe`, `DSR`, and `exposure_pct` compute strictly on post-warmup effective trading days; quarterly stability includes only complete quarters with `>= 45` valid days.
- **4% Risk-Free Benchmark (`--rf-annual-pct 4.0`) & Benchmark Persistence**: Always outputs `cagr_pct`, `excess_cagr_pct`, `sharpe_excess_ann`, `sharpe_log_excess_ann`, `calmar_excess`, `ann_vol_pct`, `active_days`, `exposure_pct`, and `closed_roundtrips` in `replication_report.json`, and persists `btc_benchmark_daily_ret` in `daily_mtm_equity.csv`.
- **Metric Bug Fixes**: Emits `ARITHMETIC_GEOMETRIC_SHARPE_DIVERGENCE` whenever geometric ROI is negative while arithmetic Sharpe is positive (or arithmetic vs log excess Sharpe invert); excludes forced `end_of_window` closeouts from `closed_roundtrips` and `htar`; UTC-aligns `tsmom` `rebalance_every_bars` anchors via `(ts_ms // bar_ms) % rebal_n == 0`.
- **`--mode auto` Default & Parameter Whitelist**: `--mode auto` resolves `long_short_neutral` vs `long_only` from `enabled_directions` / `top_k_short` / `gross_short_target` (preventing silent short-leg drops); `validate_kernel_params` rejects unknown/misspelled `kernel_params` keys against `ALLOWED_KERNEL_PARAM_KEYS`.
- **Auto HTML Refresh**: Automatically refreshes `<pkg_dir>/report.html` upon completion.

### Unified Causal Kernels (`--kernel auto` resolves from `strategy_spec.json["archetype"]`)
1. **`passive_wick_ladder`** (`archetype == "passive_wick_ladder"`):
   - State machine `FLAT -> ARMED -> OPEN -> COOLDOWN`; anchors strictly use `open[t]` or `close[t-1]`; declarative causal `entry_filters` (**ZERO `eval()`**).
   - **Stop-first on EVERY bar including fill bars** (honoring adverse open gaps); `next_bar_strict` never triggers fill-bar TP; `close_confirmed` forbidden on `VIRGIN_LOCKBOX`.
   - Short-gamma `Hardened` specs pair catastrophe stop with structural caps (`max_rungs`, `margin_per_rung_cap_pct_equity`); Dev-only `--risk-audit` detects `SHORT_GAMMA_STOP_PARADOX`.
2. **`cross_sectional_rotational`** (`archetype == "cross_sectional_stat_arb"`):
   - Uses `build_causal_universe_mask(..., shift_bars=1)` with rolling volume lookbacks and listing-age hygiene (`min_history_bars` / `min_history_days`).
   - **Qty-exact L/S accounting + Pure-Short Basket Support**: Allows `top_k_long=0` with `top_k_short > 0` (`gross_short_target` defaults to `gross_leverage` / `1.0`); charges fees strictly on delta-notional; settles exact funding `-dir * fr * qty * close_px`; hardened per-leg stops (`per_leg_stop_pct`), prior-day EOD vol-targeting (`target_ann_vol_pct`), and hysteresis DD throttle (`dd_throttle_pct`).
   - Factors: `ret_1d/3d/7d/14d/20d/30d`, `skip14_2`, `vol_adj_skip14_2`, `vol_adj_ret_14d/30d`, `lowvol_mom_30d`, `liq_mom_carry_30d`, `funding_carry`, `funding_carry_7d`, plus `min_long_score` / `max_short_score`, `long_leg_mode`, `hysteresis_buffer`, `short_funding_floor_3d_bps`, `max_abs_funding_8h_bps`, `cash_regime_rule`.
3. **`asymmetric_cta`** (`archetype == "trend_momentum_breakout"` / `"mean_reversion_oscillator"` / CTA fallback):
   - 9 strictly causal (`shift(1)`/`shift(2)`, `next_bar_strict`) entry primitives: `donchian_breakout`, `ema_trend_pullback`, `mean_reversion_zscore`, `ema_cross`, `rsi_reversion`, `rsi_momentum`, `bollinger_breakout`, `bollinger_reversion`, `tsmom` (UTC-aligned cadence).
   - 5 causal completed-bar signal exits (`exit_primitive`): `none`, `ma_exit` (`trend`/`reversion`), `ema_cross_exit`, `signal_flip`, and **`donchian_exit`** (`v0.7.0`, custom `exit_lookback`, e.g., Turtle 20d entry / 10d exit).
   - Take-profit options: `fixed_tp_pct` (`take_profit_pct`) and **`atr_tp_mult`** (`v0.7.0`, causal `entry_px ± atr_tp_mult * atr_lag`, strictly after stop-first SL check).
   - Sizing modes: `inv_vol`, `equal_notional`, `vol_target` (strictly lagged EWMA/rolling vol).
   - Extra whitelisted causal filter features (`shift(1)`): `rsi_2`, `rsi_14`, **`adx_14`** (`v0.7.0`, causal Wilder ADX), `dist_sma200_pct`, `dist_ema200_pct`, `bb_zscore_20`.
4. **`pairs_spread`** (`archetype == "pairs_spread"`):
   - Strictly causal (`<= t-1` ONLY) 2-symbol `market_neutral` or `ratio_rotation` (`rolling_ols`, `log_ratio`, `ratio`), atomic dual-leg stop-first & 4-leg fees/funding.
5. **`funding_carry`** (`archetype == "funding_carry_arb"`):
   - Strictly causal single-venue Spot-Perp delta-neutral carry. Loads optional `<market_dir>/spot/` OHLCV (`spot_open/high/low/close`) for real intrabar basis MDD; without separate Spot/Mark feed emits `SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED` (capping Virgin Lockbox verdict at `INCONCLUSIVE_BASIS_PROXY`).

### Hard Governance Guards (Exit Code `2` on Violation)
- `text_spec` specs with `RED` (`HIGH_INSTITUTIONAL_BARRIER`, excluding tool-only `UNSUPPORTED_KERNEL_PRIMITIVE`), `BLACK` (`REJECTED_DISCRETIONARY`), missing, or mismatched `feasibility` are refused.
- Zero total cost rejected unless `--allow-zero-cost-debug`.
- `--timing close_confirmed` rejected on `VIRGIN_LOCKBOX` or non-`passive_wick_ladder` kernels.
- `--ablate-components` & `--risk-audit` restricted to `--eval-tag DEV`.
- `--eval-tag VIRGIN_LOCKBOX` verifies `lockbox_freeze.json` SHA-256, frozen spec equality, and frozen `universe_top_n` / `mode` / `exec_tf`; refuses execution if `.lockbox_unsealed.lock` already exists.
- Unified strategy-root `trial_ledger.jsonl` (`fcntl.flock` locked, split-filtered) feeds dual-bound `N_raw` & `N_eff_corr` Lo(2002) HAC-DSR & HAC-MinTRL.

---

## 2. `rea-quant diagnose-gap` — Unified 4-Layer Dev-Only Error-Diff & Scorecard

```bash
rea-quant diagnose-gap <ledger_or_pkg_dir> \
  --market-dir <market_dir> \
  [--sim <replicate_out_dir_or_sim_trades_json>] \
  --dev-end <ISO8601|epoch_ms> \
  [--dev-start <ISO8601|epoch_ms>] \
  [--eval-tag DEV|SPENT_DIAGNOSTIC] \
  [--match-tol-min 60] [--match-tol-hours 4,12] \
  [--universe-top-n 80] [--rebalance-hour-utc auto|<0..23>] \
  [--n-subperiods 3] [--fdr-alpha 0.05] [--max-clauses 3] \
  [--virgin-manifest <path>] [--trial-ledger <path>] [-o <out_dir>]
```

- **Layer A**: Event-level 1-to-1 TP/FP/FN error-diff + Mann-Whitney/Cliff's `δ`/BH-FDR + Dev-only LOSO filter shortlist with Recall Preservation Guard.
- **Layer B**: XS Top-K overlap & `FP_HIGH_VOL_OUTLIER_BIAS` auditor over causal universe mask.
- **Layer C**: Two-channel causal cash-switch regime auditor (exogenous & prior-day endogenous).
- **Layer D**: EOD MTM vs closed-trade behavioral scorecard (`EXACT_SYSTEMATIC_CLONE` / `BEHAVIORAL_SKELETON_WITH_RESIDUAL_GAP` / `UNREPLICATED_OR_SPURIOUS`).
- **Hard Barriers**: Exits code `2` with zero files written if `dev_end_ms >= virgin_start_ts_ms`; `--eval-tag SPENT_DIAGNOSTIC` prohibits refitting (`candidate_filters = []`).
