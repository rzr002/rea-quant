"""Free historical OHLCV, 1s aggTrades, probability-curve, and mark-price loader & fetcher."""

from __future__ import annotations

import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MARK_DIR_NAMES = frozenset(
    {"mark", "mark_1m", "mark_price", "mark_price_1m", "mark_klines", "mark_klines_1m", "mark_5m", "mark_15m", "mark_1h"}
)
SPOT_DIR_NAMES = frozenset(
    {"spot", "spot_klines", "spot_1m", "spot_5m", "spot_15m", "spot_1h", "spot_4h", "spot_1d"}
)
S1_DIR_NAMES = frozenset({"1s", "micro_1s", "agg_1s", "bars_1s", "trades_1s"})
MTF_DIR_MAP = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
    "context_5m": "5m",
    "context_15m": "15m",
    "context_1h": "1h",
    "context_4h": "4h",
    "context_1d": "1d",
}
FUNDING_DIR_NAMES = frozenset({"funding", "funding_rates"})
OI_DIR_NAMES = frozenset({"oi", "open_interest", "oi_1h"})
SKIP_EXACT_NAMES = frozenset(
    {
        "manifest.json",
        "universe_manifest.json",
        "meta.json",
        "metadata.json",
        "index.json",
        "summary.json",
        "protocol.json",
        "exchangeinfo.json",
        "exchange_info.json",
        "fetch_manifest.json",
        "hl_meta.json",
        "poly_meta.json",
    }
)
_KNOWN_SUFFIX_RE = re.compile(
    r"(?:_mark_price|_mark|_spot|_funding|_oi|_klines|_ohlcv|_bars|_trades|_1s|_1m|_3m|_5m|_15m|_30m|_1h|_2h|_4h|_6h|_12h|_1d)+$",
    flags=re.IGNORECASE,
)


def parse_timestamp_ms(value: str | int | float | None) -> int | None:
    """Parse an ISO-8601 UTC timestamp string, epoch seconds, or epoch ms into UTC epoch milliseconds."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        v = float(value)
        if not np.isfinite(v) or v <= 0:
            return None
        iv = int(round(v))
        if iv > 10**14:
            return iv // 1000
        if iv < 10**11:
            return iv * 1000
        return iv
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return parse_timestamp_ms(float(s))
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(round(dt.timestamp() * 1000.0))


def normalize_timestamp_col(series: pd.Series) -> pd.Series:
    """Normalize timestamps to UTC epoch ms (handles 10-digit sec, 13-digit ms, 16-digit Binance Spot us)."""
    vals = pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")
    vals = np.where(vals > 10**14, vals // 1000, vals)
    vals = np.where((vals > 0) & (vals < 10**11), vals * 1000, vals)
    return pd.Series(vals, index=series.index, dtype="int64")


def infer_bar_interval_sec(df: pd.DataFrame | None) -> float:
    """Deterministically infer median bar interval (seconds) from OHLCV/price timestamps."""
    if df is None or df.empty or "ts_ms" not in df.columns:
        return 60.0
    cached = df.attrs.get("bar_interval_sec")
    if isinstance(cached, (int, float)) and cached > 0:
        return float(cached)
    ts = df["ts_ms"].to_numpy(dtype=np.int64)
    if len(ts) < 2:
        if "resolution_seconds" in df.columns:
            rs = pd.to_numeric(df["resolution_seconds"], errors="coerce").dropna()
            if not rs.empty and float(rs.iloc[0]) > 0:
                return float(rs.iloc[0])
        return 60.0
    diffs = np.diff(np.unique(ts))
    pos_diffs = diffs[diffs > 0]
    if len(pos_diffs) == 0:
        return 60.0
    sec = max(1.0, float(np.median(pos_diffs)) / 1000.0)
    df.attrs["bar_interval_sec"] = sec
    return sec


def format_bar_resolution(bar_sec: float) -> str:
    """Human-readable bar resolution tag (`1s`, `1m`, `5m`, `15m`, `1h`, `4h`, `1d`)."""
    s = int(round(bar_sec))
    if s <= 1:
        return "1s"
    if s < 60:
        return f"{s}s"
    if s % 86400 == 0:
        return f"{s // 86400}d"
    if s % 3600 == 0:
        return f"{s // 3600}h"
    if s % 60 == 0:
        return f"{s // 60}m"
    return f"{s}s"


def lookup_market_df(
    market_map: dict[str, pd.DataFrame],
    canonical_symbol: str,
    raw_symbol: str | None = None,
) -> pd.DataFrame | None:
    """Look up a symbol's DataFrame with HIP-3 (`:`/`__`), case, and `raw_symbol` (`token_id`) fallback."""
    if not market_map:
        return None
    candidates: list[str] = []
    for cand in (
        canonical_symbol,
        raw_symbol,
        canonical_symbol.upper(),
        raw_symbol.upper() if raw_symbol else None,
        canonical_symbol.replace(":", "__"),
        canonical_symbol.upper().replace(":", "__"),
        canonical_symbol.replace("__", ":"),
        canonical_symbol.upper().replace("__", ":"),
    ):
        if cand and cand not in candidates:
            candidates.append(cand)
    for k in candidates:
        if k in market_map:
            return market_map[k]
    return None


def _normalize_symbol_from_stem(stem: str) -> str:
    """Normalize a local market filename stem into a canonical symbol key."""
    # Preserve pure numeric Polymarket uint256 token IDs or prediction slugs with colons
    if stem.isdigit() and len(stem) >= 12:
        return stem
    cleaned = _KNOWN_SUFFIX_RE.sub("", stem)
    if not cleaned:
        cleaned = stem
    # HIP-3 filesystem-safe separator `XYZ__EWY` -> `XYZ:EWY`
    if "__" in cleaned:
        cleaned = cleaned.replace("__", ":")
    # If stem contains a hyphenated prediction slug or lowercase colon outcome, preserve case
    if "-" in cleaned and ":" in cleaned:
        return cleaned
    if cleaned.startswith("@"):
        return cleaned
    return cleaned.upper()


def _normalize_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    col_map = {str(c).lower().strip(): c for c in df.columns}
    ts_col = next(
        (col_map[k] for k in ("ts_ms", "open_time", "open_time_ms", "timestamp", "t", "time") if k in col_map),
        None,
    )
    if ts_col is None:
        # Binance Vision headerless kline CSV: [open_time, o, h, l, c, v, close_time, quote_vol, ...]
        if df.shape[1] >= 6:
            out = pd.DataFrame(
                {
                    "ts_ms": normalize_timestamp_col(df.iloc[:, 0]),
                    "open": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
                    "high": pd.to_numeric(df.iloc[:, 2], errors="coerce"),
                    "low": pd.to_numeric(df.iloc[:, 3], errors="coerce"),
                    "close": pd.to_numeric(df.iloc[:, 4], errors="coerce"),
                    "volume": pd.to_numeric(df.iloc[:, 5], errors="coerce"),
                }
            )
            if df.shape[1] >= 8:
                out["quote_volume"] = pd.to_numeric(df.iloc[:, 7], errors="coerce")
            if df.shape[1] >= 10:
                tb_base = pd.to_numeric(df.iloc[:, 9], errors="coerce")
                out["taker_buy_ratio"] = (tb_base / out["volume"].replace(0, np.nan)).clip(0.0, 1.0)
            out = out.dropna(subset=["open", "high", "low", "close"]).sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
            out.attrs["bar_interval_sec"] = infer_bar_interval_sec(out)
            out.attrs["series_type"] = "ohlcv"
            return out
        raise ValueError("Cannot recognize OHLCV or price-curve columns")

    out = pd.DataFrame({"ts_ms": normalize_timestamp_col(df[ts_col])})
    has_ohlc = any(a in col_map for a in ("open", "o", "close", "c"))
    price_src = next((col_map[a] for a in ("price", "p", "mid", "mark_price") if a in col_map), None)

    if not has_ohlc and price_src is not None:
        # Single-series probability/price curve (e.g. Polymarket /v2/prices-history)
        px = pd.to_numeric(df[price_src], errors="coerce")
        out["open"] = px
        out["high"] = px
        out["low"] = px
        out["close"] = px
        out["volume"] = pd.to_numeric(df[col_map["volume"]], errors="coerce") if "volume" in col_map else 0.0
        series_type = "probability_curve" if (px.dropna().ge(0.0).all() and px.dropna().le(1.0 + 1e-6).all()) else "price_series"
    else:
        for std, aliases in (
            ("open", ("open", "o")),
            ("high", ("high", "h")),
            ("low", ("low", "l")),
            ("close", ("close", "c")),
            ("volume", ("volume", "v", "vol", "quote_volume")),
        ):
            src = next((col_map[a] for a in aliases if a in col_map), None)
            out[std] = pd.to_numeric(df[src], errors="coerce") if src else np.nan
        # Fill missing O/H/L from close if only close exists
        if out["close"].notna().any():
            for col in ("open", "high", "low"):
                if out[col].isna().all():
                    out[col] = out["close"]
        series_type = "ohlcv"

    for opt in (
        "mark_open",
        "mark_high",
        "mark_low",
        "mark_close",
        "spot_open",
        "spot_high",
        "spot_low",
        "spot_close",
        "index_close",
        "funding_rate",
        "quote_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "taker_buy_ratio",
        "resolution_seconds",
    ):
        if opt in col_map:
            out[opt] = pd.to_numeric(df[col_map[opt]], errors="coerce")

    if "taker_buy_ratio" not in out.columns:
        if "taker_buy_base_volume" in out.columns and "volume" in out.columns:
            denom = out["volume"].replace(0, np.nan)
            out["taker_buy_ratio"] = (out["taker_buy_base_volume"] / denom).clip(0.0, 1.0)
        elif df.shape[1] >= 10 and ts_col is None:
            pass

    out = out.dropna(subset=["open", "high", "low", "close"]).sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    out = out[out["ts_ms"] > 0].reset_index(drop=True)
    out.attrs["bar_interval_sec"] = infer_bar_interval_sec(out)
    out.attrs["series_type"] = series_type
    return out


def _normalize_funding_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize standalone funding settlement DataFrame -> `(funding_time_ms, funding_rate[, mark_price])`."""
    col_map = {str(c).lower().strip(): c for c in df.columns}
    ts_col = next(
        (col_map[k] for k in ("funding_time_ms", "fundingtime", "ts_ms", "timestamp", "time") if k in col_map),
        None,
    )
    fr_col = next(
        (col_map[k] for k in ("funding_rate", "fundingrate", "rate") if k in col_map),
        None,
    )
    if ts_col is None or fr_col is None:
        raise ValueError("Cannot recognize funding_time_ms / funding_rate columns")
    out = pd.DataFrame(
        {
            "funding_time_ms": normalize_timestamp_col(df[ts_col]),
            "funding_rate": pd.to_numeric(df[fr_col], errors="coerce"),
        }
    )
    mp_col = next((col_map[k] for k in ("mark_price", "markprice", "mark_close") if k in col_map), None)
    if mp_col is not None:
        out["mark_price"] = pd.to_numeric(df[mp_col], errors="coerce")
    out = (
        out.dropna(subset=["funding_time_ms", "funding_rate"])
        .query("funding_time_ms > 0")
        .sort_values("funding_time_ms")
        .drop_duplicates("funding_time_ms")
        .reset_index(drop=True)
    )
    return out


def _normalize_oi_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize open-interest DataFrame -> `(ts_ms, open_interest_usd)`."""
    col_map = {str(c).lower().strip(): c for c in df.columns}
    ts_col = next((col_map[k] for k in ("ts_ms", "timestamp", "time", "open_time") if k in col_map), None)
    oi_col = next(
        (
            col_map[k]
            for k in ("open_interest_usd", "sumopeninterestvalue", "oi_usd", "open_interest", "sumopeninterest")
            if k in col_map
        ),
        None,
    )
    if ts_col is None or oi_col is None:
        raise ValueError("Cannot recognize ts_ms / open_interest_usd columns")
    out = pd.DataFrame(
        {
            "ts_ms": normalize_timestamp_col(df[ts_col]),
            "open_interest_usd": pd.to_numeric(df[oi_col], errors="coerce"),
        }
    )
    out = (
        out.dropna(subset=["ts_ms", "open_interest_usd"])
        .query("ts_ms > 0")
        .sort_values("ts_ms")
        .drop_duplicates("ts_ms")
        .reset_index(drop=True)
    )
    out.attrs["bar_interval_sec"] = infer_bar_interval_sec(out)
    return out


def resample_ohlcv_causal(df: pd.DataFrame, target_tf: str) -> pd.DataFrame:
    """Causally resample OHLCV bars to UTC-aligned `target_tf`, strictly dropping incomplete trailing bars."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["ts_ms", "open", "high", "low", "close", "volume"])
    bar_ms = _tf_to_ms(target_tf)
    src_bar_ms = max(1_000, int(round(infer_bar_interval_sec(df) * 1000.0)))
    ordered = df.sort_values("ts_ms").reset_index(drop=True)
    if bar_ms <= src_bar_ms:
        out = ordered.copy()
        out.attrs["bar_interval_sec"] = src_bar_ms / 1000.0
        return out

    work = ordered.copy()
    work["_bucket_ts"] = (work["ts_ms"].astype("int64") // bar_ms) * bar_ms
    agg: dict[str, Any] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "ts_ms": "max",
    }
    if "quote_volume" in work.columns:
        agg["quote_volume"] = "sum"
    if "mark_close" in work.columns:
        agg["mark_close"] = "last"
    if "mark_open" in work.columns:
        agg["mark_open"] = "first"
    if "mark_high" in work.columns:
        agg["mark_high"] = "max"
    if "mark_low" in work.columns:
        agg["mark_low"] = "min"
    if "spot_open" in work.columns:
        agg["spot_open"] = "first"
    if "spot_high" in work.columns:
        agg["spot_high"] = "max"
    if "spot_low" in work.columns:
        agg["spot_low"] = "min"
    if "spot_close" in work.columns:
        agg["spot_close"] = "last"
    if "taker_buy_ratio" in work.columns:
        agg["taker_buy_ratio"] = "mean"
    if "funding_rate" in work.columns:
        agg["funding_rate"] = "sum"

    grouped = work.groupby("_bucket_ts", sort=True).agg(agg)
    max_src_ts = grouped.pop("ts_ms")
    grouped = grouped.reset_index().rename(columns={"_bucket_ts": "ts_ms"})

    # Strictly drop incomplete trailing bucket whose latest source bar ends before bucket close!
    if not grouped.empty:
        last_bucket = int(grouped["ts_ms"].iloc[-1])
        last_src_end = int(max_src_ts.iloc[-1]) + src_bar_ms
        if last_src_end < last_bucket + bar_ms:
            grouped = grouped.iloc[:-1].reset_index(drop=True)

    grouped.attrs["bar_interval_sec"] = bar_ms / 1000.0
    grouped.attrs["series_type"] = ordered.attrs.get("series_type", "ohlcv")
    return grouped


def _strip_known_ext(filename: str) -> str:
    for ext in (".csv.gz", ".parquet", ".csv", ".json"):
        if filename.lower().endswith(ext):
            return filename[: -len(ext)]
    return filename


def _load_manifest_if_present(root: Path) -> dict[str, Any]:
    mf_path = root / "universe_manifest.json"
    if not mf_path.exists():
        return {}
    try:
        data = json.loads(mf_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _enforce_cutoff_on_df(df: pd.DataFrame, ts_col: str, cutoff_ts_ms: int | None, source_label: str) -> None:
    if cutoff_ts_ms is None or cutoff_ts_ms <= 0 or df is None or df.empty or ts_col not in df.columns:
        return
    max_ts = int(df[ts_col].max())
    if max_ts > cutoff_ts_ms:
        raise ValueError(
            f"Market data cutoff violation in {source_label}: max {ts_col}={max_ts} exceeds "
            f"universe_manifest cutoff_ts_ms={cutoff_ts_ms}"
        )


def _read_table_file(p: Path) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    low = p.name.lower()
    meta: dict[str, Any] = {}
    if low.endswith(".parquet"):
        return pd.read_parquet(p), meta
    if low.endswith(".json"):
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows = None
        if isinstance(raw, dict):
            if isinstance(raw.get("bars"), list) and raw["bars"]:
                rows = raw["bars"]
            elif isinstance(raw.get("data"), list) and raw["data"]:
                rows = raw["data"]
            elif isinstance(raw.get("history"), list) and raw["history"]:
                rows = raw["history"]
            if raw.get("position_id"):
                meta["position_id"] = str(raw["position_id"])
            if raw.get("token_id"):
                meta["token_id"] = str(raw["token_id"])
            if raw.get("canonical_symbol"):
                meta["canonical_symbol"] = str(raw["canonical_symbol"])
        elif isinstance(raw, list) and raw:
            rows = raw
        if not rows:
            return None, meta
        return pd.DataFrame(rows), meta
    return pd.read_csv(p, compression="infer"), meta


def load_local_market_context(
    market_dir: str | Path,
    enforce_manifest_cutoff: bool = True,
) -> dict[str, Any]:
    """Load complete local market context: primary OHLCV, 1s bars, MTF subdirs, funding, OI & manifest."""
    root = Path(market_dir)
    ohlcv: dict[str, pd.DataFrame] = {}
    mark_1m: dict[str, pd.DataFrame] = {}
    spot_ohlcv: dict[str, pd.DataFrame] = {}
    bars_1s: dict[str, pd.DataFrame] = {}
    ohlcv_mtf: dict[str, dict[str, pd.DataFrame]] = {}
    funding_map: dict[str, pd.DataFrame] = {}
    oi_map: dict[str, pd.DataFrame] = {}
    btc_fallback: pd.DataFrame | None = None
    manifest = _load_manifest_if_present(root) if root.exists() else {}
    cutoff_ts_ms = int(manifest["cutoff_ts_ms"]) if (enforce_manifest_cutoff and manifest.get("cutoff_ts_ms")) else None

    if not root.exists():
        return {
            "ohlcv": ohlcv,
            "spot": spot_ohlcv,
            "bars_1s": bars_1s,
            "ohlcv_mtf": ohlcv_mtf,
            "funding": funding_map,
            "oi": oi_map,
            "manifest": manifest,
        }

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = [part.lower() for part in p.relative_to(root).parts]
        if any(skip_dir in rel_parts for skip_dir in ("autonomous", "sources", "index_price_1m")):
            continue
        low = p.name.lower()
        parent_low = p.parent.name.lower() if p.parent != root else ""
        if not low.endswith((".parquet", ".csv", ".csv.gz", ".json")):
            continue
        if low in SKIP_EXACT_NAMES or low.startswith(("manifest_", "metadata_", "exchangeinfo", "protocol_")):
            continue

        stem = _strip_known_ext(p.name)
        stem_low = stem.lower()

        # 1. Standalone funding directory or *_funding files
        is_funding = (parent_low in FUNDING_DIR_NAMES) or stem_low.endswith("_funding")
        if is_funding:
            try:
                raw_df, _ = _read_table_file(p)
                if raw_df is None or raw_df.empty:
                    continue
                fdf = _normalize_funding_df(raw_df)
            except Exception:
                continue
            _enforce_cutoff_on_df(fdf, "funding_time_ms", cutoff_ts_ms, str(p))
            if not fdf.empty:
                sym = _normalize_symbol_from_stem(stem)
                if sym in funding_map:
                    fdf = (
                        pd.concat([funding_map[sym], fdf], ignore_index=True)
                        .sort_values("funding_time_ms")
                        .drop_duplicates("funding_time_ms")
                        .reset_index(drop=True)
                    )
                funding_map[sym] = fdf
            continue

        # 2. Standalone OI directory or *_oi files
        is_oi = (parent_low in OI_DIR_NAMES) or stem_low.endswith("_oi")
        if is_oi:
            try:
                raw_df, _ = _read_table_file(p)
                if raw_df is None or raw_df.empty:
                    continue
                oidf = _normalize_oi_df(raw_df)
            except Exception:
                continue
            _enforce_cutoff_on_df(oidf, "ts_ms", cutoff_ts_ms, str(p))
            if not oidf.empty:
                sym = _normalize_symbol_from_stem(stem)
                if sym in oi_map:
                    oidf = (
                        pd.concat([oi_map[sym], oidf], ignore_index=True)
                        .sort_values("ts_ms")
                        .drop_duplicates("ts_ms")
                        .reset_index(drop=True)
                    )
                    oidf.attrs["bar_interval_sec"] = infer_bar_interval_sec(oidf)
                oi_map[sym] = oidf
            continue

        is_btc_alias = stem_low in ("btc_1m", "btc_5m", "btc_15m", "btc_1h")
        is_1s = (
            parent_low in S1_DIR_NAMES
            or parent_low.startswith(("1s_", "micro_1s", "agg_1s", "bars_1s"))
            or stem_low.endswith("_1s")
            or "_1s_" in stem_low
        )
        is_mark = (
            parent_low in MARK_DIR_NAMES
            or parent_low.startswith("mark_")
            or parent_low.endswith("_mark")
            or stem_low.endswith("_mark")
            or "_mark_" in stem_low
            or "_mark_price" in stem_low
        )
        is_spot = (
            parent_low in SPOT_DIR_NAMES
            or parent_low.startswith("spot_")
            or stem_low.endswith("_spot")
        )
        mtf_key = MTF_DIR_MAP.get(parent_low) if (not is_1s and not is_mark and not is_spot) else None

        extra_aliases: list[str] = []
        sym = _normalize_symbol_from_stem(stem)
        try:
            raw_df, meta = _read_table_file(p)
            if raw_df is None or raw_df.empty:
                continue
            if meta.get("position_id"):
                stem = meta["position_id"]
            if meta.get("token_id"):
                sym = meta["token_id"]
                extra_aliases.append(meta["token_id"])
            if meta.get("canonical_symbol"):
                extra_aliases.append(meta["canonical_symbol"])
            df = _normalize_ohlcv_df(raw_df)
        except Exception:
            continue

        if df.empty:
            continue
        _enforce_cutoff_on_df(df, "ts_ms", cutoff_ts_ms, str(p))

        if mtf_key is not None:
            tf_bucket = ohlcv_mtf.setdefault(mtf_key, {})
            if sym in tf_bucket:
                merged_df = (
                    pd.concat([tf_bucket[sym], df], ignore_index=True)
                    .sort_values("ts_ms")
                    .drop_duplicates("ts_ms")
                    .reset_index(drop=True)
                )
                merged_df.attrs["bar_interval_sec"] = infer_bar_interval_sec(merged_df)
                merged_df.attrs["series_type"] = df.attrs.get("series_type", "ohlcv")
                tf_bucket[sym] = merged_df
            else:
                tf_bucket[sym] = df
            continue

        if is_btc_alias and not is_mark and not is_1s:
            btc_fallback = df
            continue

        if is_1s:
            target, keys = bars_1s, [stem]
        elif is_mark:
            target, keys = mark_1m, [sym]
        elif is_spot:
            target, keys = spot_ohlcv, [sym]
        else:
            target = ohlcv
            keys = [sym]
            for al in extra_aliases:
                if al and al not in keys:
                    keys.append(al)

        for key in keys:
            if key in target:
                merged_df = (
                    pd.concat([target[key], df], ignore_index=True)
                    .sort_values("ts_ms")
                    .drop_duplicates("ts_ms")
                    .reset_index(drop=True)
                )
                merged_df.attrs["bar_interval_sec"] = infer_bar_interval_sec(merged_df)
                merged_df.attrs["series_type"] = df.attrs.get("series_type", "ohlcv")
                target[key] = merged_df
            else:
                target[key] = df

    # If no root-level primary OHLCV files exist but MTF subdirs do, promote finest MTF as primary OHLCV
    if not ohlcv and ohlcv_mtf:
        finest_tf = min(ohlcv_mtf.keys(), key=_tf_to_ms)
        ohlcv = {k: v.copy() for k, v in ohlcv_mtf[finest_tf].items()}
        for v in ohlcv.values():
            v.attrs["bar_interval_sec"] = infer_bar_interval_sec(v)

    if btc_fallback is not None and "BTCUSDT" not in ohlcv:
        ohlcv["BTCUSDT"] = btc_fallback

    # Attach mark_high, mark_low, mark_close to primary OHLCV where available
    for sym, mdf in mark_1m.items():
        if sym in ohlcv and "close" in mdf.columns:
            rename_map = {"close": "mark_close"}
            cols = ["ts_ms", "close"]
            if "high" in mdf.columns:
                cols.append("high")
                rename_map["high"] = "mark_high"
            if "low" in mdf.columns:
                cols.append("low")
                rename_map["low"] = "mark_low"
            base = ohlcv[sym]
            drop_existing = [c for c in rename_map.values() if c in base.columns]
            if drop_existing:
                base = base.drop(columns=drop_existing)
            merged = pd.merge(base, mdf[cols].rename(columns=rename_map), on="ts_ms", how="left")
            merged.attrs.update(ohlcv[sym].attrs)
            ohlcv[sym] = merged

    # Attach spot_open, spot_high, spot_low, spot_close from optional `spot/` subdir onto primary OHLCV & MTF subdirs
    def _attach_spot(target_map: dict[str, pd.DataFrame], sym_k: str, spot_df: pd.DataFrame, tf_override: str | None = None) -> None:
        if sym_k not in target_map or "close" not in spot_df.columns:
            return
        base = target_map[sym_k]
        sdf_use = spot_df
        s_ms = int(round(infer_bar_interval_sec(spot_df) * 1000.0))
        eff_tf = tf_override
        if eff_tf is None and not base.empty:
            base_sec = infer_bar_interval_sec(base)
            if int(round(base_sec * 1000.0)) > s_ms:
                cand_tf = format_bar_resolution(base_sec)
                if cand_tf in MTF_DIR_MAP:
                    eff_tf = cand_tf
        if eff_tf is not None and _tf_to_ms(eff_tf) > s_ms:
            sdf_use = resample_ohlcv_causal(spot_df, eff_tf)
        if sdf_use.empty:
            return
        s_rename = {"open": "spot_open", "high": "spot_high", "low": "spot_low", "close": "spot_close"}
        s_cols = ["ts_ms"] + [c for c in ("open", "high", "low", "close") if c in sdf_use.columns]
        s_rmap = {k: v for k, v in s_rename.items() if k in s_cols}
        drop_existing = [c for c in s_rmap.values() if c in base.columns]
        if drop_existing:
            base = base.drop(columns=drop_existing)
        merged = pd.merge(base, sdf_use[s_cols].rename(columns=s_rmap), on="ts_ms", how="left")
        merged.attrs.update(target_map[sym_k].attrs)
        target_map[sym_k] = merged

    for sym, sdf in spot_ohlcv.items():
        _attach_spot(ohlcv, sym, sdf)
        for tf_k, tf_map in ohlcv_mtf.items():
            _attach_spot(tf_map, sym, sdf, tf_override=tf_k)

    return {
        "ohlcv": ohlcv,
        "spot": spot_ohlcv,
        "bars_1s": bars_1s,
        "ohlcv_mtf": ohlcv_mtf,
        "funding": funding_map,
        "oi": oi_map,
        "manifest": manifest,
    }


def load_local_market_dir(
    market_dir: str | Path,
    enforce_manifest_cutoff: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Backward-compatible 2-tuple loader returning `(ohlcv, bars_1s)` with optional manifest cutoff enforcement."""
    ctx = load_local_market_context(market_dir, enforce_manifest_cutoff=enforce_manifest_cutoff)
    return ctx["ohlcv"], ctx["bars_1s"]


# ---------------------------------------------------------------------------
# Survivorship-Free Causal Rolling-Volume Universe Builder (`XS-V03-01`)
# ---------------------------------------------------------------------------


@dataclass
class CausalUniversePanel:
    """Aligned cross-sectional OHLCV + funding panel paired with a strictly causal eligibility mask."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    quote_volume: pd.DataFrame
    funding_rate: pd.DataFrame
    eligible_mask: pd.DataFrame
    bar_interval_sec: float
    manifest: dict[str, Any] = field(default_factory=dict)


def build_causal_universe_mask(
    ohlcv_map: dict[str, pd.DataFrame],
    top_n: int = 80,
    vol_lookback_days: float = 14.0,
    min_history_days: float | None = None,
    min_history_bars: int | None = None,
    min_median_daily_vol_usd: float = 0.0,
    shift_bars: int = 1,
    exclude_symbols: set[str] | None = None,
) -> pd.DataFrame:
    """Build a strictly causal boolean eligibility mask `(ts_ms x symbol)` using rolling lagged quote volume.

    Invariants:
    - `shift_bars >= 1` is mandatory (raises `ValueError` otherwise).
    - Lookbacks scale dynamically from inferred modal `bar_sec` (never hardcoded `* 24`).
    - Default listing-age floor requires `>= 30 days` (`720` 1h bars, time-scaled `max(20, round(30*86400/bar_sec))`)
      strictly prior to bar `t`, scaling gracefully only on short synthetic panels (`< target_bars`) when neither
      `min_history_bars` nor `min_history_days` is explicitly supplied.
    - Mutating `quote_volume` or `close` for any `t >= t0` leaves `eligible.loc[:t0]` bit-for-bit identical!
    """
    if shift_bars < 1:
        raise ValueError(f"shift_bars must be >= 1 to prevent lookahead, got {shift_bars}")
    if not ohlcv_map:
        return pd.DataFrame()

    excl = {s.upper() for s in (exclude_symbols or set())}
    valid_items: list[tuple[str, pd.DataFrame]] = []
    bar_secs: list[float] = []
    for sym, df in sorted(ohlcv_map.items()):
        if sym.upper() in excl or df is None or df.empty:
            continue
        if df.attrs.get("series_type") == "probability_curve":
            continue
        valid_items.append((sym, df))
        bar_secs.append(infer_bar_interval_sec(df))

    if not valid_items:
        return pd.DataFrame()

    modal_bar_sec = float(Counter(int(round(x)) for x in bar_secs).most_common(1)[0][0])
    bars_per_day = max(1, int(round(86_400.0 / max(modal_bar_sec, 1.0))))
    vol_bars = max(1, int(round(vol_lookback_days * bars_per_day)))
    min_vol_periods = max(1, min(vol_bars, bars_per_day))

    qv_series: dict[str, pd.Series] = {}
    close_series: dict[str, pd.Series] = {}
    for sym, df in valid_items:
        idx = df["ts_ms"].to_numpy(dtype=np.int64)
        c = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
        if "quote_volume" in df.columns and df["quote_volume"].notna().any():
            qv = pd.to_numeric(df["quote_volume"], errors="coerce").to_numpy(dtype=float)
        else:
            vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            qv = vol * np.maximum(c, 0.0)
        qv_series[sym] = pd.Series(qv, index=idx)
        close_series[sym] = pd.Series(c, index=idx)

    qv_df = pd.DataFrame(qv_series).sort_index()
    close_df = pd.DataFrame(close_series).sort_index()

    # Resolve causal minimum listing-age floor (strictly prior bars before bar t)
    if min_history_bars is not None:
        min_hist_bars = max(1, int(min_history_bars))
    elif min_history_days is not None:
        min_hist_bars = max(1, int(round(float(min_history_days) * bars_per_day)))
    else:
        target_30d_bars = max(20, int(round(30.0 * 86_400.0 / max(modal_bar_sec, 1.0))))
        max_panel_bars = len(close_df)
        if max_panel_bars < target_30d_bars:
            min_hist_bars = max(1, min(int(round(7.0 * bars_per_day)), max(1, max_panel_bars // 4)))
        else:
            min_hist_bars = target_30d_bars

    # Strictly causal lag BEFORE rolling & ranking: row t depends ONLY on bars <= t - shift_bars!
    qv_lag = qv_df.shift(shift_bars)
    close_lag = close_df.shift(shift_bars)

    rolling_bar_vol = qv_lag.rolling(vol_bars, min_periods=min_vol_periods).mean()
    rolling_daily_vol = rolling_bar_vol * float(bars_per_day)
    hist_bars = close_lag.notna().cumsum()

    # Rank strictly across lagged rolling volume (highest volume = rank 1)
    vol_rank = rolling_daily_vol.rank(axis=1, ascending=False, method="first")
    eligible = (
        (vol_rank <= float(top_n))
        & (hist_bars >= min_hist_bars)
        & (rolling_daily_vol >= float(min_median_daily_vol_usd))
        & close_lag.notna()
    )
    return eligible.fillna(False).astype(bool)


def build_causal_universe_panel(
    ohlcv_map: dict[str, pd.DataFrame],
    funding_map: dict[str, pd.DataFrame] | None = None,
    manifest: dict[str, Any] | None = None,
    top_n: int = 80,
    vol_lookback_days: float = 14.0,
    min_history_days: float | None = None,
    min_history_bars: int | None = None,
    min_median_daily_vol_usd: float = 0.0,
    shift_bars: int = 1,
    exclude_symbols: set[str] | None = None,
) -> CausalUniversePanel:
    """Build an aligned OHLCV + funding + causal eligibility mask panel for cross-sectional kernels & audits."""
    eligible = build_causal_universe_mask(
        ohlcv_map,
        top_n=top_n,
        vol_lookback_days=vol_lookback_days,
        min_history_days=min_history_days,
        min_history_bars=min_history_bars,
        min_median_daily_vol_usd=min_median_daily_vol_usd,
        shift_bars=shift_bars,
        exclude_symbols=exclude_symbols,
    )
    if eligible.empty:
        empty = pd.DataFrame()
        return CausalUniversePanel(empty, empty, empty, empty, empty, empty, empty, 3600.0, manifest or {})

    idx = eligible.index
    syms = list(eligible.columns)
    bar_secs = [infer_bar_interval_sec(ohlcv_map[s]) for s in syms if s in ohlcv_map]
    modal_bar_sec = float(Counter(int(round(x)) for x in bar_secs).most_common(1)[0][0]) if bar_secs else 3600.0
    bar_ms = max(1_000, int(round(modal_bar_sec * 1000.0)))

    o_cols, h_cols, l_cols, c_cols, qv_cols, fr_cols = {}, {}, {}, {}, {}, {}
    fmap = funding_map or {}
    for s in syms:
        df = ohlcv_map[s]
        s_idx = df["ts_ms"].to_numpy(dtype=np.int64)
        o_cols[s] = pd.Series(df["open"].to_numpy(dtype=float), index=s_idx).reindex(idx)
        h_cols[s] = pd.Series(df["high"].to_numpy(dtype=float), index=s_idx).reindex(idx)
        l_cols[s] = pd.Series(df["low"].to_numpy(dtype=float), index=s_idx).reindex(idx)
        c_arr = df["close"].to_numpy(dtype=float)
        c_cols[s] = pd.Series(c_arr, index=s_idx).reindex(idx)
        if "quote_volume" in df.columns and df["quote_volume"].notna().any():
            qv_arr = pd.to_numeric(df["quote_volume"], errors="coerce").to_numpy(dtype=float)
        else:
            qv_arr = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float) * np.maximum(c_arr, 0.0)
        qv_cols[s] = pd.Series(qv_arr, index=s_idx).reindex(idx)

        # Exact bar-aligned funding rate (0.0 on non-settlement bars)
        if s in fmap and fmap[s] is not None and not fmap[s].empty:
            fdf = fmap[s].copy()
            fdf["_bar_ts"] = (fdf["funding_time_ms"].astype("int64") // bar_ms) * bar_ms
            f_ser = fdf.groupby("_bar_ts")["funding_rate"].sum()
            fr_cols[s] = f_ser.reindex(idx).fillna(0.0)
        elif "funding_rate" in df.columns:
            fr_cols[s] = pd.Series(
                pd.to_numeric(df["funding_rate"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                index=s_idx,
            ).reindex(idx).fillna(0.0)
        else:
            fr_cols[s] = pd.Series(0.0, index=idx)

    return CausalUniversePanel(
        open=pd.DataFrame(o_cols, index=idx),
        high=pd.DataFrame(h_cols, index=idx),
        low=pd.DataFrame(l_cols, index=idx),
        close=pd.DataFrame(c_cols, index=idx),
        quote_volume=pd.DataFrame(qv_cols, index=idx),
        funding_rate=pd.DataFrame(fr_cols, index=idx),
        eligible_mask=eligible,
        bar_interval_sec=modal_bar_sec,
        manifest=dict(manifest or {}),
    )


def validate_causal_universe(
    bundle: Any,
    archetype: str | None = None,
) -> dict[str, Any]:
    """Audit whether the loaded market universe suffers from ex-post ledger-only survivorship bias."""
    ledger_syms = {p.canonical_symbol for p in getattr(bundle, "positions", [])} | {
        f.canonical_symbol for f in getattr(bundle, "fills", [])
    }
    market_syms = set((getattr(bundle, "market_ohlcv", None) or {}).keys())
    manifest = getattr(bundle, "market_manifest", None) or {}
    universe_mode = str(manifest.get("universe_mode") or "ledger_only")
    extra_non_ledger = len(market_syms - ledger_syms)
    warnings: list[str] = []

    # Multi-symbol portfolio (>=8 symbols or cross_sectional_stat_arb) with market_syms ⊆ ledger_syms ∪ {top benchmarks}
    # and no venue_top_liquid manifest -> EXPOST_UNIVERSE_SURVIVORSHIP_BIAS!
    bench_allowance = {"BTCUSDT", "ETHUSDT"}
    is_multi_portfolio = (len(ledger_syms) >= 8) or (archetype == "cross_sectional_stat_arb")
    if market_syms and is_multi_portfolio and universe_mode != "venue_top_liquid":
        if (market_syms - bench_allowance).issubset(ledger_syms) or extra_non_ledger < 3:
            warnings.append("EXPOST_UNIVERSE_SURVIVORSHIP_BIAS")

    if manifest.get("survivorship_caveat"):
        # Transparently pass through active-listing caveat without mislabeling as ledger-only bias
        caveat = str(manifest["survivorship_caveat"])
    else:
        caveat = "ledger_only_expost_symbols" if "EXPOST_UNIVERSE_SURVIVORSHIP_BIAS" in warnings else None

    return {
        "universe_mode": universe_mode,
        "ledger_symbols_count": len(ledger_syms),
        "market_symbols_count": len(market_syms),
        "extra_non_ledger_symbols": extra_non_ledger,
        "survivorship_caveat": caveat,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Built-in Geo-451-Safe Market Data Auto-Fetcher (`rea-quant fetch-market`)
# ---------------------------------------------------------------------------

_DEFAULT_UA = {"User-Agent": "Mozilla/5.0 (compatible; rea-quant/0.3)"}


def _http_get_bytes(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=_DEFAULT_UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_post_json(url: str, body: dict[str, Any], timeout: int = 25) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **_DEFAULT_UA},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _tf_to_ms(tf: str) -> int:
    mapping = {
        "1m": 60_000,
        "3m": 180_000,
        "5m": 300_000,
        "15m": 900_000,
        "30m": 1_800_000,
        "1h": 3_600_000,
        "4h": 14_400_000,
        "1d": 86_400_000,
    }
    return mapping.get(tf, 60_000)


def _fetch_binance_um_klines_rest(
    symbol: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    endpoint: str = "klines",
    sleep_sec: float = 0.15,
) -> pd.DataFrame | None:
    """Fetch Binance UM Futures klines or markPriceKlines via geo-safe `www.binance.com/fapi/v1`."""
    qsym = urllib.parse.quote(symbol, safe="")
    step_ms = _tf_to_ms(tf)
    rows: list[list[Any]] = []
    cur = start_ms
    hosts = [
        f"https://www.binance.com/fapi/v1/{endpoint}",
        f"https://fapi.binance.com/fapi/v1/{endpoint}",
    ]
    if endpoint == "klines":
        hosts.append("https://data-api.binance.vision/api/v3/klines")

    active_host = None
    for _ in range(300):
        if cur >= end_ms:
            break
        qs = f"symbol={qsym}&interval={tf}&startTime={cur}&endTime={end_ms}&limit=1500"
        batch = None
        host_order = [active_host, *[h for h in hosts if h != active_host]] if active_host else hosts
        for h in host_order:
            try:
                raw = _http_get_bytes(f"{h}?{qs}", timeout=20)
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, list):
                    batch = parsed
                    active_host = h
                    break
            except Exception:
                continue
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if last_open < cur or len(batch) < 1000:
            break
        cur = last_open + step_ms
        time.sleep(sleep_sec)

    if not rows:
        return None
    df = pd.DataFrame(rows)
    return _normalize_ohlcv_df(df)


def _fetch_binance_spot_klines_rest(
    symbol: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    sleep_sec: float = 0.15,
) -> pd.DataFrame | None:
    """Fetch Binance Spot klines via geo-safe `data-api.binance.vision/api/v3/klines` (for real spot-perp basis)."""
    qsym = urllib.parse.quote(symbol, safe="")
    step_ms = _tf_to_ms(tf)
    rows: list[list[Any]] = []
    cur = start_ms
    hosts = [
        "https://data-api.binance.vision/api/v3/klines",
        "https://api.binance.com/api/v3/klines",
    ]
    active_host = None
    for _ in range(300):
        if cur >= end_ms:
            break
        qs = f"symbol={qsym}&interval={tf}&startTime={cur}&endTime={end_ms}&limit=1000"
        batch = None
        host_order = [active_host, *[h for h in hosts if h != active_host]] if active_host else hosts
        for h in host_order:
            try:
                raw = _http_get_bytes(f"{h}?{qs}", timeout=20)
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, list):
                    batch = parsed
                    active_host = h
                    break
            except Exception:
                continue
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if last_open > 10**14:
            last_open //= 1000
        if last_open < cur or len(batch) < 900:
            break
        cur = last_open + step_ms
        time.sleep(sleep_sec)
    if not rows:
        return None
    return _normalize_ohlcv_df(pd.DataFrame(rows))


def _fetch_binance_um_funding_rest(
    symbol: str,
    start_ms: int,
    end_ms: int,
    sleep_sec: float = 0.15,
) -> pd.DataFrame | None:
    qsym = urllib.parse.quote(symbol, safe="")
    rows: list[dict[str, Any]] = []
    cur = start_ms
    for _ in range(60):
        if cur >= end_ms:
            break
        qs = f"symbol={qsym}&startTime={cur}&endTime={end_ms}&limit=1000"
        batch = None
        for host in (
            "https://www.binance.com/fapi/v1/fundingRate",
            "https://fapi.binance.com/fapi/v1/fundingRate",
        ):
            try:
                raw = _http_get_bytes(f"{host}?{qs}", timeout=20)
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, list):
                    batch = parsed
                    break
            except Exception:
                continue
        if not batch:
            break
        rows.extend(batch)
        last_t = int(batch[-1]["fundingTime"])
        if last_t <= cur or len(batch) < 1000:
            break
        cur = last_t + 1
        time.sleep(sleep_sec)
    if not rows:
        return None
    fdf = pd.DataFrame(
        {
            "funding_time_ms": [int(r["fundingTime"]) for r in rows],
            "ts_ms": [int(r["fundingTime"]) for r in rows],
            "funding_rate": [float(r["fundingRate"]) for r in rows],
            **(
                {"mark_price": [float(r["markPrice"]) if r.get("markPrice") not in (None, "") else np.nan for r in rows]}
                if any("markPrice" in r for r in rows)
                else {}
            ),
        }
    )
    return fdf.sort_values("funding_time_ms").drop_duplicates("funding_time_ms").reset_index(drop=True)


def _fetch_binance_um_oi_rest(
    symbol: str,
    start_ms: int,
    end_ms: int,
    period: str = "1h",
    sleep_sec: float = 0.15,
) -> pd.DataFrame | None:
    """Best-effort Binance UM Open Interest history (typically 30d retention)."""
    qsym = urllib.parse.quote(symbol, safe="")
    rows: list[dict[str, Any]] = []
    cur = start_ms
    for _ in range(25):
        if cur >= end_ms:
            break
        qs = f"symbol={qsym}&period={period}&startTime={cur}&endTime={end_ms}&limit=500"
        batch = None
        for host in (
            "https://www.binance.com/futures/data/openInterestHist",
            "https://fapi.binance.com/futures/data/openInterestHist",
        ):
            try:
                raw = _http_get_bytes(f"{host}?{qs}", timeout=20)
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, list):
                    batch = parsed
                    break
            except Exception:
                continue
        if not batch:
            break
        rows.extend(batch)
        last_t = int(batch[-1]["timestamp"])
        if last_t <= cur or len(batch) < 500:
            break
        cur = last_t + 1
        time.sleep(sleep_sec)
    if not rows:
        return None
    df = pd.DataFrame(
        {
            "ts_ms": [int(r["timestamp"]) for r in rows],
            "open_interest_usd": [float(r.get("sumOpenInterestValue") or r.get("sumOpenInterest") or 0.0) for r in rows],
        }
    )
    return df.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)


def _fetch_binance_um_universe_metadata(universe_size: int = 100) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Fetch public Binance UM PERPETUAL USDT contracts ranked by 24h quoteVolume."""
    ex_info = None
    tickers = None
    for host in ("https://www.binance.com/fapi/v1", "https://fapi.binance.com/fapi/v1"):
        if ex_info is None:
            try:
                ex_info = json.loads(_http_get_bytes(f"{host}/exchangeInfo", timeout=20).decode("utf-8"))
            except Exception:
                pass
        if tickers is None:
            try:
                tickers = json.loads(_http_get_bytes(f"{host}/ticker/24hr", timeout=20).decode("utf-8"))
            except Exception:
                pass

    sym_meta: dict[str, dict[str, Any]] = {}
    if isinstance(ex_info, dict):
        for s in ex_info.get("symbols") or []:
            if s.get("contractType") == "PERPETUAL" and s.get("quoteAsset") == "USDT":
                sym = str(s["symbol"]).upper()
                sym_meta[sym] = {
                    "onboard_ts_ms": int(s.get("onboardDate") or 0) or None,
                    "quote_asset": str(s.get("quoteAsset") or "USDT"),
                    "contract_type": str(s.get("contractType") or "PERPETUAL"),
                    "asset_class": "crypto_perp",
                }

    ranked: list[tuple[str, float]] = []
    if isinstance(tickers, list):
        for tk in tickers:
            sym = str(tk.get("symbol") or "").upper()
            if sym_meta and sym not in sym_meta:
                continue
            if not sym_meta and not sym.endswith("USDT"):
                continue
            try:
                qv = float(tk.get("quoteVolume") or 0.0)
            except Exception:
                qv = 0.0
            ranked.append((sym, qv))
    ranked.sort(key=lambda x: x[1], reverse=True)
    top_syms = [s for s, _ in ranked[: max(1, universe_size)]]
    return top_syms, sym_meta


def _fetch_binance_vision_zip_klines(
    symbol: str,
    tf: str,
    start_ms: int,
    end_ms: int,
    kind: str = "klines",
) -> pd.DataFrame | None:
    """Fallback monthly ZIP downloader from `data.binance.vision` S3 (zero geo-blocks, URL-encoded Unicode)."""
    qsym = urllib.parse.quote(symbol, safe="")
    dt0 = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
    dt1 = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc)
    months: list[tuple[int, int]] = []
    y, m = dt0.year, dt0.month
    while (y, m) <= (dt1.year, dt1.month):
        months.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    frames: list[pd.DataFrame] = []
    for yr, mo in months:
        tag = f"{yr:04d}-{mo:02d}"
        url = f"https://data.binance.vision/data/futures/um/monthly/{kind}/{qsym}/{tf}/{qsym}-{tf}-{tag}.zip"
        try:
            zbytes = _http_get_bytes(url, timeout=25)
            with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
                for name in zf.namelist():
                    if name.endswith(".csv"):
                        with zf.open(name) as fh:
                            df_part = pd.read_csv(fh)
                            frames.append(_normalize_ohlcv_df(df_part))
        except Exception:
            continue
    if not frames:
        return None
    full = pd.concat(frames, ignore_index=True).sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
    return full[(full["ts_ms"] >= start_ms) & (full["ts_ms"] <= end_ms)].reset_index(drop=True)


def _fetch_hyperliquid_candles(
    raw_coin: str,
    tf: str,
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame | None:
    """Fetch Hyperliquid `candleSnapshot` preserving exact case-sensitive `raw_coin` (e.g. `xyz:EWY`, `@151`)."""
    try:
        resp = _http_post_json(
            "https://api.hyperliquid.xyz/info",
            {"type": "candleSnapshot", "req": {"coin": raw_coin, "interval": tf, "startTime": start_ms, "endTime": end_ms}},
            timeout=20,
        )
        if not isinstance(resp, list) or not resp:
            return None
        rows = [
            {
                "ts_ms": int(c["t"]),
                "open": float(c["o"]),
                "high": float(c["h"]),
                "low": float(c["l"]),
                "close": float(c["c"]),
                "volume": float(c.get("v") or 0.0),
            }
            for c in resp
        ]
        return _normalize_ohlcv_df(pd.DataFrame(rows))
    except Exception:
        return None


def _fetch_hyperliquid_funding(
    raw_coin: str,
    start_ms: int,
    end_ms: int,
    sleep_sec: float = 0.25,
) -> pd.DataFrame | None:
    """Fetch paginated Hyperliquid `fundingHistory` with polite 429 retry/backoff (`M-02`)."""
    rows: list[dict[str, Any]] = []
    cur = max(0, int(start_ms))
    for _ in range(30):
        batch = None
        for attempt in range(4):
            try:
                batch = _http_post_json(
                    "https://api.hyperliquid.xyz/info",
                    {"type": "fundingHistory", "coin": raw_coin, "startTime": cur, "endTime": int(end_ms)},
                    timeout=20,
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(0.5 * (2**attempt))
                    continue
                batch = None
                break
            except Exception:
                if attempt < 3:
                    time.sleep(0.5 * (2**attempt))
                    continue
                batch = None
                break
        if not isinstance(batch, list) or not batch:
            break
        last_t = cur
        for item in batch:
            t_val = int(item.get("time") or 0)
            if t_val <= 0 or t_val > int(end_ms):
                continue
            rows.append(
                {
                    "funding_time_ms": t_val,
                    "funding_rate": float(item.get("fundingRate") or 0.0),
                }
            )
            if t_val > last_t:
                last_t = t_val
        if len(batch) < 500 or last_t <= cur:
            break
        cur = last_t + 1
        time.sleep(sleep_sec)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return df.sort_values("funding_time_ms").drop_duplicates("funding_time_ms").reset_index(drop=True)


def _fetch_polymarket_prices_history(
    token_id: str,
    canonical_symbol: str,
    start_ms: int,
    end_ms: int,
    bucket_seconds: int = 60,
) -> dict[str, Any] | None:
    """Fetch Polymarket v2 `/v2/prices-history` with automatic 60s -> 600s retention fallback."""
    s_sec = max(0, int(start_ms // 1000))
    e_sec = max(s_sec + 60, int(end_ms // 1000))
    for bucket in (bucket_seconds, 600, 3600):
        if bucket < bucket_seconds:
            continue
        qs = urllib.parse.urlencode(
            {"token_id": token_id, "start": s_sec, "end": e_sec, "bucket_seconds": bucket, "limit": 1000}
        )
        try:
            raw = _http_get_bytes(f"https://data-api.polymarket.com/v2/prices-history?{qs}", timeout=20)
            parsed = json.loads(raw.decode("utf-8"))
            data = parsed.get("data") if isinstance(parsed, dict) else None
            if isinstance(data, list) and len(data) > 0:
                return {
                    "token_id": token_id,
                    "canonical_symbol": canonical_symbol,
                    "bucket_seconds": bucket,
                    "data": data,
                }
        except Exception:
            continue
    return None


def _resolve_hl_binance_um_candidates(sym: str, raw_sym: str) -> list[str]:
    """Resolve generic Binance UM fallback symbols for Hyperliquid perps (`k<SYM>` -> `1000<SYM>USDT`, zero hardcoded coins)."""
    s_clean = str(sym or "").strip()
    r_clean = str(raw_sym or "").strip()
    if not s_clean or ":" in r_clean or ":" in s_clean or r_clean.startswith("@") or s_clean.startswith("@"):
        return []
    candidates: list[str] = [s_clean]
    base = r_clean.split("/")[0].split("-")[0]
    m = re.fullmatch(r"k([A-Z0-9]{2,})", base)
    if m:
        alt = f"1000{m.group(1)}USDT"
        if alt not in candidates:
            candidates.append(alt)
    return candidates


def fetch_market_data_for_bundle(
    bundle: Any,
    out_dir: str | Path,
    tf: str = "1m",
    top_n: int = 25,
    benchmark: str | None = "BTCUSDT",
    include_mark_price: bool = False,
    include_funding: bool = False,
    pad_days: int = 2,
    sleep_sec: float = 0.15,
    universe_mode: str = "ledger_only",
    universe_size: int = 100,
    pre_window_days: int = 0,
    cutoff_utc: str | int | None = None,
    context_tfs: list[str] | tuple[str, ...] | None = None,
    include_oi: bool = False,
    include_spot: bool = False,
    skip_existing: bool = False,
) -> dict[str, Any]:
    """Fetch geo-451-safe market context bars, optional venue_top_liquid universe, MTF, funding, OI & spot."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w0, w1 = bundle.window_ms
    if w0 <= 0 or w1 <= 0:
        return {"fetched": 0, "skipped": 0, "failed": [], "out_dir": str(out)}

    cutoff_ts_ms = parse_timestamp_ms(cutoff_utc)
    pad_start_ms = max(pad_days, pre_window_days) * 86_400_000
    pad_end_ms = pad_days * 86_400_000
    start_ms = max(0, w0 - pad_start_ms)
    end_ms = w1 + pad_end_ms
    if cutoff_ts_ms is not None:
        end_ms = min(end_ms, cutoff_ts_ms)

    # Rank ledger symbols by position count / notional
    sym_rank: Counter[str] = Counter()
    sym_raw_map: dict[str, str] = {}
    for p in bundle.positions:
        sym_rank[p.canonical_symbol] += 1
        if p.raw_symbol and p.canonical_symbol not in sym_raw_map:
            sym_raw_map[p.canonical_symbol] = p.raw_symbol
    for f in bundle.fills:
        if f.canonical_symbol not in sym_rank:
            sym_rank[f.canonical_symbol] += 1
        if f.raw_symbol and f.canonical_symbol not in sym_raw_map:
            sym_raw_map[f.canonical_symbol] = f.raw_symbol

    ledger_syms = set(sym_rank.keys())
    venue_meta: dict[str, dict[str, Any]] = {}
    if universe_mode == "venue_top_liquid" and bundle.venue != "polymarket":
        top_liquid, venue_meta = _fetch_binance_um_universe_metadata(universe_size=universe_size)
        targets = list(dict.fromkeys([*top_liquid, *list(ledger_syms)]))
    else:
        targets = [sym for sym, _ in sym_rank.most_common(top_n)]

    if benchmark and bundle.venue != "polymarket" and benchmark not in targets:
        targets.append(benchmark)

    clean_context_tfs = [c.strip() for c in (context_tfs or []) if c and c.strip() and c.strip() != tf]
    fetched: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []
    manifest_symbols: dict[str, dict[str, Any]] = {}
    manifest_warnings: list[str] = []
    hl_cap_truncated_syms: list[str] = []
    oi_cov_ratios: list[float] = []
    oi_dev_cov_ratios: list[float] = []

    if bundle.venue == "polymarket":
        for sym in targets:
            tid = sym_raw_map.get(sym, "")
            if not tid:
                failed.append(sym)
                continue
            payload = _fetch_polymarket_prices_history(tid, sym, start_ms, end_ms)
            if payload:
                if cutoff_ts_ms is not None and isinstance(payload.get("data"), list):
                    filtered_data = []
                    for item in payload["data"]:
                        if not isinstance(item, dict):
                            continue
                        raw_t = next(
                            (
                                v
                                for k, v in item.items()
                                if str(k).lower().strip() in ("ts_ms", "open_time", "open_time_ms", "timestamp", "t", "time")
                                and v is not None
                            ),
                            None,
                        )
                        t_ms = parse_timestamp_ms(raw_t)
                        if t_ms is not None and t_ms < cutoff_ts_ms:
                            filtered_data.append(item)
                    if not filtered_data:
                        failed.append(sym)
                        time.sleep(sleep_sec)
                        continue
                    payload = dict(payload, data=filtered_data)
                (out / f"{tid}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
                fetched.append(sym)
                manifest_symbols[sym] = {"in_ledger": sym in ledger_syms, "asset_class": "prediction"}
            else:
                failed.append(sym)
            time.sleep(sleep_sec)
        manifest_doc = {
            "schema": "rea-quant-universe/1",
            "venue": bundle.venue,
            "universe_mode": universe_mode,
            "tf": tf,
            "context_tfs": clean_context_tfs,
            "start_ts_ms": start_ms,
            "cutoff_ts_ms": cutoff_ts_ms,
            "survivorship_caveat": None,
            "oi_coverage_audit": {"oi_requested": False, "oi_ledger_coverage_pct": 0.0, "oi_dev_coverage_pct": 0.0, "warning": None},
            "symbols": manifest_symbols,
        }
        (out / "universe_manifest.json").write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")
        return {"venue": bundle.venue, "fetched": len(fetched), "symbols": fetched, "failed": failed, "out_dir": str(out)}

    for sym in targets:
        raw_sym = sym_raw_map.get(sym, sym)
        safe_name = sym.replace(":", "__")
        primary_out = out / f"{safe_name}.csv.gz"
        spot_out = out / "spot" / f"{safe_name}.csv.gz"
        funding_out = out / "funding" / f"{safe_name}_funding.csv.gz"
        ctx_all_exist = all((out / ctf / f"{safe_name}.csv.gz").exists() for ctf in clean_context_tfs)
        if (
            skip_existing
            and primary_out.exists()
            and ctx_all_exist
            and (not include_spot or spot_out.exists())
            and (not include_funding or funding_out.exists())
        ):
            skipped.append(sym)
            vmeta = venue_meta.get(sym.upper(), {})
            manifest_symbols[sym] = {
                "in_ledger": sym in ledger_syms,
                "onboard_ts_ms": vmeta.get("onboard_ts_ms"),
                "quote_asset": vmeta.get("quote_asset", "USDT"),
                "contract_type": vmeta.get("contract_type", "PERPETUAL"),
                "asset_class": vmeta.get("asset_class", "crypto_perp"),
                "skipped_existing": True,
            }
            continue
        df = None
        from_hl_candles = False
        binance_source_symbol: str | None = None
        hl_bin_cands = _resolve_hl_binance_um_candidates(sym, raw_sym) if bundle.venue == "hyperliquid" else []
        if skip_existing and primary_out.exists():
            try:
                raw_local, _ = _read_table_file(primary_out)
                if raw_local is not None and not raw_local.empty:
                    df = _normalize_ohlcv_df(raw_local)
                    binance_source_symbol = sym
            except Exception:
                df = None
        if df is None or df.empty:
            if bundle.venue == "hyperliquid":
                df = _fetch_hyperliquid_candles(raw_sym, tf, start_ms, end_ms)
                if df is not None and not df.empty:
                    from_hl_candles = True
                else:
                    for b_cand in hl_bin_cands:
                        cand_df = _fetch_binance_um_klines_rest(b_cand, tf, start_ms, end_ms, sleep_sec=sleep_sec)
                        if cand_df is None or cand_df.empty:
                            cand_df = _fetch_binance_vision_zip_klines(b_cand, tf, start_ms, end_ms, kind="klines")
                        if cand_df is not None and not cand_df.empty:
                            df = cand_df
                            binance_source_symbol = b_cand
                            break
            else:
                df = _fetch_binance_um_klines_rest(sym, tf, start_ms, end_ms, sleep_sec=sleep_sec)
                if df is None or df.empty:
                    df = _fetch_binance_vision_zip_klines(sym, tf, start_ms, end_ms, kind="klines")
                if df is not None and not df.empty:
                    binance_source_symbol = sym

        if df is None or df.empty:
            failed.append(sym)
            continue

        bar_ms = _tf_to_ms(tf)
        hl_cap_truncated = False
        if from_hl_candles and len(df) >= 4900 and (
            int(df["ts_ms"].iloc[0]) > start_ms + bar_ms * 10
            or int(df["ts_ms"].iloc[-1]) < end_ms - bar_ms * 10
        ):
            hl_cap_truncated = True
            hl_cap_truncated_syms.append(sym)
            if "HYPERLIQUID_5000_CANDLE_CAP_TRUNCATED" not in manifest_warnings:
                manifest_warnings.append("HYPERLIQUID_5000_CANDLE_CAP_TRUNCATED")

        if cutoff_ts_ms is not None:
            df = df[(df["ts_ms"] + bar_ms - 1) <= cutoff_ts_ms].reset_index(drop=True)
            if df.empty:
                failed.append(sym)
                continue

        if include_mark_price and bundle.venue != "hyperliquid":
            mdf = _fetch_binance_um_klines_rest(sym, tf, start_ms, end_ms, endpoint="markPriceKlines", sleep_sec=sleep_sec)
            if mdf is None or mdf.empty:
                mdf = _fetch_binance_vision_zip_klines(sym, tf, start_ms, end_ms, kind="markPriceKlines")
            if mdf is not None and not mdf.empty:
                if cutoff_ts_ms is not None:
                    mdf = mdf[(mdf["ts_ms"] + bar_ms - 1) <= cutoff_ts_ms].reset_index(drop=True)
                df = pd.merge(
                    df,
                    mdf[["ts_ms", "high", "low", "close"]].rename(
                        columns={"high": "mark_high", "low": "mark_low", "close": "mark_close"}
                    ),
                    on="ts_ms",
                    how="left",
                )

        safe_name = sym.replace(":", "__")
        nonzero_funding_bars = 0
        funding_source: str | None = None
        if include_funding:
            fdf = None
            cand_source: str | None = None
            if bundle.venue == "hyperliquid":
                fdf = _fetch_hyperliquid_funding(raw_sym, start_ms, end_ms, sleep_sec=sleep_sec)
                if fdf is not None and not fdf.empty:
                    cand_source = "hyperliquid"
                else:
                    f_cands = (
                        [binance_source_symbol, *[c for c in hl_bin_cands if c != binance_source_symbol]]
                        if binance_source_symbol
                        else hl_bin_cands
                    )
                    for b_cand in f_cands:
                        cand_fdf = _fetch_binance_um_funding_rest(b_cand, start_ms, end_ms, sleep_sec=sleep_sec)
                        if cand_fdf is not None and not cand_fdf.empty:
                            fdf = cand_fdf
                            cand_source = "binance_um_fallback"
                            if binance_source_symbol is None:
                                binance_source_symbol = b_cand
                            break
            else:
                fdf = _fetch_binance_um_funding_rest(sym, start_ms, end_ms, sleep_sec=sleep_sec)
                if fdf is not None and not fdf.empty:
                    cand_source = "binance_um"
            if fdf is not None and not fdf.empty:
                if cutoff_ts_ms is not None:
                    fdf = fdf[fdf["funding_time_ms"] < cutoff_ts_ms].reset_index(drop=True)
                if not fdf.empty:
                    funding_source = cand_source
                    fdir = out / "funding"
                    fdir.mkdir(parents=True, exist_ok=True)
                    keep_fcols = [c for c in ("funding_time_ms", "funding_rate", "mark_price") if c in fdf.columns]
                    fdf[keep_fcols].to_csv(fdir / f"{safe_name}_funding.csv.gz", index=False, compression="gzip")
                    f_bar = fdf.copy()
                    f_bar["ts_ms"] = (f_bar["funding_time_ms"] // bar_ms) * bar_ms
                    # Sum all settlements landing inside each bar bucket (fixes 1d losing 2/3 Binance or 23/24 HL funding! `M-03`)
                    f_bar = f_bar.groupby("ts_ms", as_index=False)["funding_rate"].sum()
                    if "funding_rate" in df.columns:
                        df = df.drop(columns=["funding_rate"])
                    df = pd.merge(df, f_bar, on="ts_ms", how="left")
                    df["funding_rate"] = df["funding_rate"].fillna(0.0)
                    nonzero_funding_bars = int((df["funding_rate"] != 0.0).sum())

        # Optional higher-TF context bars padded by at least max(14, pre_window_days) days before w0
        for ctf in clean_context_tfs:
            ctf_ms = _tf_to_ms(ctf)
            ctf_start = max(0, w0 - max(14, pre_window_days) * 86_400_000)
            cdf = None
            if bundle.venue == "hyperliquid":
                cdf = _fetch_hyperliquid_candles(raw_sym, ctf, ctf_start, end_ms)
                if cdf is None or cdf.empty:
                    c_cands = (
                        [binance_source_symbol, *[c for c in hl_bin_cands if c != binance_source_symbol]]
                        if binance_source_symbol
                        else hl_bin_cands
                    )
                    for b_cand in c_cands:
                        cand_cdf = _fetch_binance_um_klines_rest(b_cand, ctf, ctf_start, end_ms, sleep_sec=sleep_sec)
                        if cand_cdf is None or cand_cdf.empty:
                            cand_cdf = _fetch_binance_vision_zip_klines(b_cand, ctf, ctf_start, end_ms, kind="klines")
                        if cand_cdf is not None and not cand_cdf.empty:
                            cdf = cand_cdf
                            if binance_source_symbol is None:
                                binance_source_symbol = b_cand
                            break
            else:
                cdf = _fetch_binance_um_klines_rest(sym, ctf, ctf_start, end_ms, sleep_sec=sleep_sec)
                if cdf is None or cdf.empty:
                    cdf = _fetch_binance_vision_zip_klines(sym, ctf, ctf_start, end_ms, kind="klines")
            if (cdf is None or cdf.empty) and ctf_ms > bar_ms:
                cdf = resample_ohlcv_causal(df, ctf)
            if cdf is not None and not cdf.empty:
                if cutoff_ts_ms is not None:
                    cdf = cdf[(cdf["ts_ms"] + ctf_ms - 1) <= cutoff_ts_ms].reset_index(drop=True)
                if not cdf.empty:
                    cdir = out / ctf
                    cdir.mkdir(parents=True, exist_ok=True)
                    cdf.to_csv(cdir / f"{safe_name}.csv.gz", index=False, compression="gzip")

        # Best-effort 1h Open Interest + retention coverage audit
        if include_oi and bundle.venue != "hyperliquid":
            oidf = _fetch_binance_um_oi_rest(sym, start_ms, end_ms, period="1h", sleep_sec=sleep_sec)
            win_hours = max(1.0, (min(end_ms, w1) - w0) / 3_600_000.0)
            if oidf is not None and not oidf.empty:
                if cutoff_ts_ms is not None:
                    oidf = oidf[oidf["ts_ms"] < cutoff_ts_ms].reset_index(drop=True)
                if not oidf.empty:
                    odir = out / "oi"
                    odir.mkdir(parents=True, exist_ok=True)
                    oidf.to_csv(odir / f"{safe_name}_oi.csv.gz", index=False, compression="gzip")
                    in_win_oi = oidf[(oidf["ts_ms"] >= w0) & (oidf["ts_ms"] <= min(end_ms, w1))]
                    cov = min(100.0, 100.0 * len(in_win_oi) / win_hours)
                else:
                    cov = 0.0
            else:
                cov = 0.0
            oi_dev_cov_ratios.append(cov)
            if sym in ledger_syms:
                oi_cov_ratios.append(cov)

        # Optional Binance Spot OHLCV saved into `<out>/spot/<SYM>.csv.gz` for real spot-perp basis MDD
        has_spot_saved = False
        if include_spot and bundle.venue != "hyperliquid":
            if skip_existing and spot_out.exists():
                has_spot_saved = True
            else:
                sdf = _fetch_binance_spot_klines_rest(sym, tf, start_ms, end_ms, sleep_sec=sleep_sec)
                if sdf is not None and not sdf.empty:
                    if cutoff_ts_ms is not None:
                        sdf = sdf[(sdf["ts_ms"] + bar_ms - 1) <= cutoff_ts_ms].reset_index(drop=True)
                    if not sdf.empty:
                        sdir = out / "spot"
                        sdir.mkdir(parents=True, exist_ok=True)
                        sdf.to_csv(sdir / f"{safe_name}.csv.gz", index=False, compression="gzip")
                        has_spot_saved = True

        df.to_csv(out / f"{safe_name}.csv.gz", index=False, compression="gzip")
        fetched.append(sym)
        vmeta = venue_meta.get(sym.upper(), {})
        manifest_symbols[sym] = {
            "in_ledger": sym in ledger_syms,
            "onboard_ts_ms": vmeta.get("onboard_ts_ms"),
            "quote_asset": vmeta.get("quote_asset", "USDT"),
            "contract_type": vmeta.get("contract_type", "PERPETUAL"),
            "asset_class": vmeta.get("asset_class", "crypto_perp"),
            "nonzero_funding_bars": nonzero_funding_bars,
            "funding_source": funding_source,
            "binance_source_symbol": binance_source_symbol,
            "hl_candle_cap_truncated": hl_cap_truncated,
            "has_spot_ohlcv": has_spot_saved,
        }
        time.sleep(sleep_sec)

    oi_ledger_pct = round(float(np.mean(oi_cov_ratios)), 2) if oi_cov_ratios else 0.0
    oi_dev_pct = round(float(np.mean(oi_dev_cov_ratios)), 2) if oi_dev_cov_ratios else 0.0
    oi_warning = "LOW_OI_RETENTION_COVERAGE" if (include_oi and (oi_dev_pct < 50.0 or oi_ledger_pct < 50.0)) else None

    if hl_cap_truncated_syms:
        import sys

        print(
            f"[rea-quant warning] HYPERLIQUID_5000_CANDLE_CAP_TRUNCATED on {len(hl_cap_truncated_syms)} symbol(s) "
            f"at --tf {tf} (e.g. {hl_cap_truncated_syms[:5]}); consider a coarser --tf such as 1h or 1d for full history.",
            file=sys.stderr,
        )

    manifest_doc = {
        "schema": "rea-quant-universe/1",
        "venue": bundle.venue,
        "universe_mode": universe_mode,
        "tf": tf,
        "context_tfs": clean_context_tfs,
        "start_ts_ms": start_ms,
        "cutoff_ts_ms": cutoff_ts_ms,
        "survivorship_caveat": "active_exchange_listings_snapshot" if universe_mode == "venue_top_liquid" else None,
        "warnings": manifest_warnings,
        "hl_candle_cap_truncated_symbols": hl_cap_truncated_syms,
        "oi_coverage_audit": {
            "oi_requested": bool(include_oi),
            "oi_ledger_coverage_pct": oi_ledger_pct,
            "oi_dev_coverage_pct": oi_dev_pct,
            "warning": oi_warning,
        },
        "symbols": manifest_symbols,
    }
    (out / "universe_manifest.json").write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")

    return {
        "venue": bundle.venue,
        "tf": tf,
        "universe_mode": universe_mode,
        "cutoff_ts_ms": cutoff_ts_ms,
        "fetched": len(fetched),
        "skipped": len(skipped),
        "symbols": fetched,
        "skipped_symbols": skipped,
        "failed": failed,
        "warnings": manifest_warnings,
        "hl_candle_cap_truncated_symbols": hl_cap_truncated_syms,
        "oi_coverage_audit": manifest_doc["oi_coverage_audit"],
        "out_dir": str(out),
    }


def fetch_market_data_standalone(
    out_dir: str | Path,
    symbols: list[str] | tuple[str, ...] | None = None,
    since: str | int | None = None,
    until: str | int | None = None,
    tf: str = "1h",
    benchmark: str | None = "BTCUSDT",
    include_mark_price: bool = False,
    include_funding: bool = False,
    include_oi: bool = False,
    include_spot: bool = False,
    universe_mode: str = "ledger_only",
    universe_size: int = 100,
    pre_window_days: int = 0,
    cutoff_utc: str | int | None = None,
    context_tfs: list[str] | tuple[str, ...] | None = None,
    skip_existing: bool = False,
    venue: str = "binance",
    sleep_sec: float = 0.15,
) -> dict[str, Any]:
    """Ledger-free standalone market data fetcher (`rea-quant fetch-market --symbols ... --since ... --until ...`)."""
    from rea_quant.schema import CanonicalFill, LedgerBundle

    since_ms = parse_timestamp_ms(since)
    until_ms = parse_timestamp_ms(until) if until is not None else parse_timestamp_ms(cutoff_utc)
    if until_ms is None:
        until_ms = int(datetime.now(timezone.utc).timestamp() * 1000.0)
    if since_ms is None:
        raise ValueError("Standalone fetch-market without a ledger directory requires `--since <ISO8601|epoch_ms>`.")
    if since_ms >= until_ms:
        raise ValueError(f"--since ({since_ms}) must be strictly earlier than --until ({until_ms}).")

    clean_syms = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    if not clean_syms and universe_mode != "venue_top_liquid":
        raise ValueError("Provide `--symbols BTCUSDT,ETHUSDT,...` or `--universe-mode venue_top_liquid` when no ledger dir is given.")

    stub_fills: list[CanonicalFill] = []
    seed_syms = clean_syms or ([benchmark.upper()] if benchmark else ["BTCUSDT"])
    for idx, sym in enumerate(seed_syms):
        for tag, ts_v in (("s", since_ms), ("e", until_ms)):
            stub_fills.append(
                CanonicalFill(
                    canonical_fill_id=f"standalone_{idx}_{tag}",
                    venue=venue,
                    account_id="standalone",
                    asset_class="crypto_perp",
                    raw_symbol=sym,
                    canonical_symbol=sym,
                    event_type="TRADE",
                    side="BUY",
                    timestamp_ms=int(ts_v),
                    qty=1.0,
                    price=1.0,
                    notional_quote=1.0,
                )
            )
    stub_bundle = LedgerBundle(
        name="standalone_market_fetch",
        venue=venue,
        account_id="standalone",
        source_path=str(out_dir),
        source_sha256="standalone",
        fills=stub_fills,
    )
    eff_cutoff = cutoff_utc if cutoff_utc is not None else until_ms
    return fetch_market_data_for_bundle(
        stub_bundle,
        out_dir=out_dir,
        tf=tf,
        top_n=max(25, len(clean_syms)),
        benchmark=benchmark,
        include_mark_price=include_mark_price,
        include_funding=include_funding,
        pad_days=0,
        sleep_sec=sleep_sec,
        universe_mode=universe_mode,
        universe_size=universe_size,
        pre_window_days=pre_window_days,
        cutoff_utc=eff_cutoff,
        context_tfs=context_tfs,
        include_oi=include_oi,
        include_spot=include_spot,
        skip_existing=skip_existing,
    )
