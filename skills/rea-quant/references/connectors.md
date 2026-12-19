# Supported Data Connectors & Verified Venue Quirks (2026-12)

## 1. Binance Futures Copy-Trade (`binance-copy`)
- Public unauthenticated endpoints (`lead-portfolio/{detail,performance,chart-data,position-history,order-history,transfer-history}`).
- Also accepts a local directory (`positions.json`, `orders.json`, `transfers.json`, `detail.json`, `charts.json`, `performance.json`, plus optional `--sibling <path>`).
- **Verified Quirks**:
  - **Rate-Limit HTTP 200 Envelopes**: Rapid pagination (`<1.5s`) returns HTTP 200 with `code: "11012005"` ("system busy") or `"90801003"` ("too many requests") and `data: null`. Always verify `code == "000000"`, retry with exponential backoff, use `pageSize=100` on `order-history`, and verify `fetched_count == expected_total` in `fetch_manifest.json`.
  - **`timeRange=ALL` Rejected**: `performance` and `chart-data` reject `ALL` with `code: "11012004"`; query `7D, 30D, 90D, 180D, 365D`.
  - **Retention & Visibility**: `order-history` retains only ~30–60 days (older active accounts return 0 orders). `detail.positionShow == false` hides open positions; `Partially Closed` rows carry realized `closingPnl` with `closed: null`.
  - **One-Way vs Hedge Mode**: One-Way UM accounts emit `positionSide: "BOTH"` on both opening and closing fills; reconcile across both directions within `[open - tol, close + tol]`.
  - **Non-USD Transfers**: `transfers.json` includes `BNB` `LEAD_FEE_DEPOSIT` rows — filter non-stablecoin fee deposits out of USD equity rollback.

## 2. Hyperliquid Public Info API (`hyperliquid`)
- Endpoint: `POST https://api.hyperliquid.xyz/info` (no API key).
- `userFillsByTime`: max 2,000/page, **10,000 most recent fills hard cap**. Advance with `startTime = max(time)` and dedupe on `tid`.
- **Verified Quirks**:
  - **Non-Monotonic `tid`**: `tid` is a random 50-bit ID; sorting by `(time, tid)` causes ~80%+ intra-ms `startPosition` discontinuities. Chain intra-ms fills via `startPosition + signed_delta`.
  - **Unified Accounts**: `clearinghouseState.marginSummary.accountValue` can be `"0.0"` when collateral lives in `spotClearinghouseState` (`USDC`) or HIP-3 dex states (`{"type": "clearinghouseState", "dex": "<dex>"}`). Also fetch `userNonFundingLedgerUpdates` & `portfolio`.
  - **Critical Fee Rules**: `fee` **already includes `builderFee`** (never double-subtract). Spot `@idx` buy fees can be denominated in the base asset (`feeToken: "UETH"`), requiring `fee * px` USD valuation AND `qty - fee` inventory deduction.
  - **Daily-Aggregated Funding**: Historical `userFunding` (>~20d) is rolled up daily at `00:00:00 UTC` with `delta.nSamples != null`; attribute across the full `[ts_ms, ts_ms + 24h)` UTC day. `hash` is always `0x000...`; dedupe by `(user, delta.coin, time)`.
  - **Case-Sensitive HIP-3 Symbols & 5,000-Candle Cap**: `candleSnapshot` (5,000-candle server cap) is case-sensitive (`xyz:EWY` works; `XYZ:EWY` returns empty). Preserve `raw_symbol` casing and normalize filesystem-safe `XYZ__EWY` <-> `XYZ:EWY`. When Hyperliquid truncates history at 5,000 candles, `fetch-market` emits `HYPERLIQUID_5000_CANDLE_CAP_TRUNCATED` in `universe_manifest.json`.
  - **Vault Cashflows & Paginated Ledger/Funding (`v0.4.0`)**: `userNonFundingLedgerUpdates` paginates from an immutable `orig_start` cursor and parses `vaultDeposit`, `vaultCreate`, `vaultWithdraw` (`netWithdrawnUsd` / `requestedUsd` / `usdc`), and `vaultDistribution` strictly into canonical `DEPOSIT` / `WITHDRAWAL` cashflows (flipping sign based on `vault == address` vs personal wallet). `fetch-market --include-funding` paginates `fundingHistory` with `funding_time_ms <= cutoff_ts_ms`.

## 2b. OKX Copy-Trade SWAP (`okx-copy`, `v0.4.0`)
- Public unauthenticated OKX v5 endpoints (`code == "0"`, zero API key):
  - `GET https://www.okx.com/api/v5/public/instruments?instType=SWAP` -> `okx_instruments.json` (`ctVal`, `ctMult`, `ctValCcy`, `settleCcy`, `tickSz`, `lotSz`).
  - `GET https://www.okx.com/api/v5/copytrading/public-subpositions-history?instType=SWAP&uniqueCode=<id>&limit=100[&after=<last_subPosId>]` -> `okx_positions.json` (paginated, deduplicated by `subPosId`).
  - `GET https://www.okx.com/api/v5/copytrading/public-stats?instType=SWAP&uniqueCode=<id>&lastDays=4` -> `okx_stats.json`.
  - Best-effort `GET https://www.okx.com/api/v5/copytrading/public-weekly-pnl?instType=SWAP&uniqueCode=<id>` -> `okx_weekly_pnl.json`.
- **Verified Quirks**:
  - **Mandatory Contract Multiplier (`ctVal * ctMult`)**: `subPos` is denominated in **contracts**, not base coins! Linear USDT SWAPs (`ctValCcy != "USDT"`, e.g. `BTC-USDT-SWAP` with `ctVal=0.01`) require `base_qty = |subPos| * ctVal * ctMult`; USD-quote inverse SWAPs (`ctValCcy == "USD"`) convert via `notional_usd = |subPos| * ctVal * ctMult`, `base_qty = notional_usd / openAvgPx`. Missing `okx_instruments.json` falls back to `1.0` with metadata warning `MISSING_OKX_INSTRUMENTS_JSON_CTVAL_FALLBACK_1`.
  - **Symbol Normalization & Sides**: `BTC-USDT-SWAP` -> `BTCUSDT`; handles `posSide` in `("long", "short", "net")` and preserves missing/`0` `closeTime` as `status="OPEN"`.
  - **Market Context**: `fetch-market` uses canonical perp symbols (e.g., `BTCUSDT`) against Binance UM Vision/REST public data seamlessly.

## 3. Polymarket Data API v2 (`polymarket`)
- Legacy v1 (`data-api.polymarket.com/trades`, `clob.polymarket.com/prices-history`) returned `410 Gone` as of Dec 2026.
- **Verified Quirks**:
  - Always ingest **`GET https://data-api.polymarket.com/v2/activity`** (cursor-only, `limit <= 1000`, `snake_case`, epoch **seconds**; `usdc_size` includes taker fees).
  - **Survivorship-Bias Trap**: `/v2/positions?status=CLOSED` defaults to `REALIZED_PNL DESC` (returning 100% winners across pages 1–10!). **ALWAYS pass `sort_by=TIMESTAMP&sort_direction=DESC`** and fetch `OPEN`, `REDEEMABLE`, and `CLOSED`. Note `entry_cost_usdc` is remaining open cost (`0` on closed); historical spend is `total_size * avg_price`.
  - **Protocol Cashflows**: Route `MAKER_REBATE`, `TAKER_REBATE`, `YIELD`, `REWARD`, `FEE_REBATE` to `CashflowEvent` (never `:999` BUY fills!).
  - **CTF Paired Collateral**: `SPLIT` / `MERGE` / `CONVERT` are zero-fee paired mint/burn operations on complementary outcomes (separate pure delta-neutral yield treasuries from directional trades).
  - **Long-Only ERC-1155 & Unredeemed Losers**: Enforce `allow_short=False` (clamp carry-in `REDEEM`s instead of phantom SHORT flips), and settle unredeemed `REDEEMABLE` positions with `current_price <= 0.001` as `EXPIRED_WORTHLESS` at `$0.00` (explicit `avg_exit is not None`, never falsy-zero!).
  - **`/v2/prices-history`**: Returns `{"data": [{"timestamp", "price", "resolution_seconds"}]}`. `bucket_seconds=60` retains ~8–10d; fall back automatically to `bucket_seconds=600` for older tokens.

## 4. CEX & TradFi CSV Exports (`csv`)
- Auto-detected headers for: **Generic Canonical CSV**, **Binance Spot** (unit-suffixed strings like `"0.05BTC"`), **Binance Futures**, **OKX**, **Bybit**, **IBKR Flex Query** (`LevelOfDetail=EXECUTION`), **Tradovate Fills**, and **MT4/MT5 Deals**.

## 5. Free Historical Market Context (`rea-quant fetch-market`)
- **Geo-451 Safe Fallbacks**: `fapi.binance.com` returns HTTP `451` in restricted regions; `rea-quant fetch-market` uses `https://www.binance.com/fapi/v1/klines` -> `https://data.binance.vision/data/futures/um/` (URL-encoding Unicode tickers via `urllib.parse.quote`) -> `https://data-api.binance.vision/api/v3/klines`.
- Spot Vision timestamps switched to **16-digit microseconds** in 2025 while Futures stayed **13-digit milliseconds** (`> 1e14 -> // 1000`). Avoid Stooq (JS proof-of-work).
- **v0.3–v0.7 Survivorship-Free Universe, Standalone Ledger-Free Fetch & Spot Basis Context**:
  - **Standalone Ledger-Free Fetch (`v0.7.0`)**: Run without any ledger directory for Text/Spec Mode or custom research:
    ```bash
    rea-quant fetch-market --symbols BTCUSDT,ETHUSDT --since 2023-01-01T00:00:00Z --until 2026-01-01T00:00:00Z \
      --tf 1d --pre-window-days 210 --include-funding [--include-spot] --skip-existing -o data/mkt
    ```
    Supports `--symbols` (or `--universe-mode venue_top_liquid`), `--since`, `--until`, `--pre-window-days`, `--skip-existing`, and `--include-spot`.
  - **`--include-spot` (`spot/` Subdir)**: Downloads matching Binance Spot OHLCV into `<market_dir>/spot/<SYM>.csv.gz`; `load_local_market_context` automatically attaches `spot_open/high/low/close` to primary OHLCV (and resampled MTF subdirs) so `funding_carry` calculates real intrabar spot-perp basis drawdown instead of proxy-only estimates.
  - `--universe-mode venue_top_liquid --universe-size 100 --pre-window-days 30 --cutoff-utc <ISO>`: fetches union of top liquid public venue contracts + ledger symbols, truncates all saved rows `<= cutoff_ts_ms`, and writes `universe_manifest.json` (enforced by `load_local_market_dir(..., enforce_manifest_cutoff=True)`).
  - `--context-tfs 1h,4h,1d`: saves higher-TF context bars into `<market_dir>/<tf>/` joined strictly causally (`available_ts_ms = open_ts + bar_ms <= decision_ts_ms`).
  - `--include-funding`: saves standalone `<market_dir>/funding/<SYM>_funding.csv.gz` (`funding_time_ms, funding_rate, mark_price`) avoiding sparse-bar rolling-sum artifacts.
  - `--include-oi`: best-effort 1h open interest saved to `<market_dir>/oi/` with mandatory `oi_coverage_audit` in `universe_manifest.json`; any feature with `< 50%` finite Dev coverage is auto-excluded before CV/rule induction.
