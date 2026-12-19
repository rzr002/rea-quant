"""Anti-Overfitting Statistical Suite: Trial Ledger, IID + Lo(2002) HAC-DSR, MinTRL, Masters MCPT, & SHA-256 Virgin Lockbox."""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI = 0.5772156649015329

VALID_FROZEN_EXEC_TFS = frozenset({"1m", "5m", "15m", "1h", "4h", "1d"})

TOOL_PRIMITIVE_GAP_CODES = frozenset(
    {"UNSUPPORTED_KERNEL_PRIMITIVE", "UNSUPPORTED_KERNEL_INDICATOR_BARRIER"}
)

# 4-Tier Strategy Frequency DEV/Virgin Split Standards (zero Virgin peeking!)
FREQUENCY_SPLIT_TIERS: dict[str, dict[str, Any]] = {
    "intraday_hf": {
        "label": "日内高频 (1m-15m)",
        "timeframes": ("1m", "3m", "5m", "15m"),
        "recommended_min_dev_days": 60,
        "base_min_virgin_days": 30,
        "min_virgin_trades": 30,
        "min_exposure_pct": 5.0,
    },
    "swing_hourly": {
        "label": "波段小时 (1h-4h)",
        "timeframes": ("30m", "1h", "2h", "4h", "6h", "12h"),
        "recommended_min_dev_days": 180,
        "base_min_virgin_days": 60,
        "min_virgin_trades": 15,
        "min_exposure_pct": 10.0,
    },
    "daily_weekly": {
        "label": "日线周频 (1d)",
        "timeframes": ("1d",),
        "recommended_min_dev_days": 365,
        "base_min_virgin_days": 120,
        "min_virgin_trades": 10,
        "min_exposure_pct": 10.0,
    },
    "monthly_macro": {
        "label": "月频宏观 (Monthly/Macro)",
        "timeframes": ("1w", "1M", "monthly"),
        "recommended_min_dev_days": 1095,
        "base_min_virgin_days": 365,
        "min_virgin_trades": 6,
        "min_exposure_pct": 15.0,
    },
}


def compute_dsr_and_mintrl(
    returns: np.ndarray,
    trial_sharpes: list[float] | None = None,
    n_eff_override: float | None = None,
    alpha: float = 0.05,
    rf_annual_pct: float = 4.0,
    closed_roundtrips: int | None = None,
    min_roundtrips: int = 10,
) -> dict[str, Any]:
    """Compute Bailey & Lopez de Prado (2014) IID DSR AND Lo (2002) HAC Delta-Method DSR.

    Invariants enforced:
    - Uses NON-ANNUALIZED native-periodicity excess Sharpe Ratio SR_hat = (mu - rf_daily) / sigma.
    - Uses RAW Pearson kurtosis gamma4 (Normal = 3.0; scipy fisher=False).
    - Applies cross-trial variance floor max(Var(SR_trials), 1 / (T - 1)) against gaming.
    - Computes conservative HAC-adjusted MinTRL = max(MinTRL_iid, MinTRL_hac) + minimum trade guard.
    """
    r_raw = np.asarray(returns, dtype=float)
    r_raw = r_raw[np.isfinite(r_raw)]
    T = len(r_raw)
    if T < 6:
        return {
            "status": "INSUFFICIENT_OBSERVATIONS",
            "T": T,
            "rf_annual_pct": round(float(rf_annual_pct), 4),
            "underpowered_track_record": True,
        }

    rf_ann = float(rf_annual_pct)
    rf_daily = ((1.0 + rf_ann / 100.0) ** (1.0 / 365.0) - 1.0) if (1.0 + rf_ann / 100.0) > 0.0 else 0.0
    r = r_raw - rf_daily

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {
            "status": "ZERO_VARIANCE",
            "T": T,
            "rf_annual_pct": round(rf_ann, 4),
            "underpowered_track_record": True,
        }

    sr_native = mu / sd
    skew = float(stats.skew(r, bias=False)) if T >= 8 else 0.0
    kurt_raw = float(stats.kurtosis(r, fisher=False, bias=False)) if T >= 8 else 3.0
    lag1_ac = (
        float(np.corrcoef(r[:-1], r[1:])[0, 1])
        if (T >= 4 and float(np.std(r[:-1])) > 1e-12 and float(np.std(r[1:])) > 1e-12)
        else 0.0
    )

    # Expected maximum null Sharpe hurdle SR* across N_eff trials
    trials = [float(x) for x in (trial_sharpes or [sr_native]) if np.isfinite(x)]
    n_eff = float(n_eff_override) if n_eff_override is not None else max(1.0, float(len(trials)))
    if n_eff <= 1.0:
        sr_star = 0.0
    else:
        emp_var = float(np.var(trials, ddof=1)) if len(trials) >= 2 else 0.0
        var_floor = max(emp_var, 1.0 / max(1, T - 1))
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_eff))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_eff * math.e)))
        sr_star = math.sqrt(var_floor) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    # 1. Standard non-normal IID variance factor (Mertens 2002 / Bailey-LdP 2014)
    v_factor = max(1e-6, 1.0 - skew * sr_native + ((kurt_raw - 1.0) / 4.0) * (sr_native**2))
    z_iid = (sr_native - sr_star) * math.sqrt(T - 1) / math.sqrt(v_factor)
    dsr_iid = float(stats.norm.cdf(z_iid))

    # 2. Lo (2002) Prop. 2 Newey-West HAC Delta-Method DSR (corrects AR(p) autocorrelation!)
    m2 = float(np.mean(r**2))
    denom = max(1e-12, m2 - mu**2)
    grad = np.array([m2 / (denom**1.5), -mu / (2.0 * (denom**1.5))], dtype=float)
    Z = np.column_stack([r - mu, (r**2) - m2])
    L = max(1, int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0)))))
    L = min(L, T - 2)
    omega = (Z.T @ Z) / T
    for lag in range(1, L + 1):
        w_bartlett = 1.0 - lag / (L + 1.0)
        gamma_l = (Z[lag:].T @ Z[:-lag]) / T
        omega = omega + w_bartlett * (gamma_l + gamma_l.T)
    se_hac = math.sqrt(max(1e-12, float(grad.T @ omega @ grad) / T))
    z_hac = (sr_native - sr_star) / se_hac
    dsr_hac = float(stats.norm.cdf(z_hac))

    dsr_conservative = min(dsr_iid, dsr_hac)

    # Minimum Track Record Length (MinTRL) at 1-alpha confidence: BOTH IID and Lo(2002) HAC-adjusted!
    z_alpha = float(stats.norm.ppf(1.0 - alpha))
    v_hac = max(v_factor, float(T) * (se_hac**2))
    if sr_native > sr_star:
        min_trl_iid = 1.0 + v_factor * ((z_alpha / (sr_native - sr_star)) ** 2)
        min_trl_hac = 1.0 + v_hac * ((z_alpha / (sr_native - sr_star)) ** 2)
        min_trl = max(min_trl_iid, min_trl_hac)
    else:
        min_trl_iid = float("inf")
        min_trl_hac = float("inf")
        min_trl = float("inf")

    insufficient_trades_guard = (closed_roundtrips is not None) and (int(closed_roundtrips) < int(min_roundtrips))
    underpowered = bool((not math.isfinite(min_trl)) or (T < min_trl) or insufficient_trades_guard)

    return {
        "status": "OK",
        "T": T,
        "rf_annual_pct": round(rf_ann, 4),
        "sr_native": round(sr_native, 5),
        "sr_ann_365": round(sr_native * math.sqrt(365.0), 3),
        "skewness": round(skew, 4),
        "kurtosis_raw": round(kurt_raw, 4),
        "lag1_autocorr": round(lag1_ac, 4),
        "n_eff_trials": round(n_eff, 2),
        "sr_star_hurdle": round(sr_star, 5),
        "dsr_iid": round(dsr_iid, 4),
        "dsr_hac": round(dsr_hac, 4),
        "dsr_conservative": round(dsr_conservative, 4),
        "min_trl_iid_periods": round(min_trl_iid, 1) if math.isfinite(min_trl_iid) else None,
        "min_trl_hac_periods": round(min_trl_hac, 1) if math.isfinite(min_trl_hac) else None,
        "min_trl_periods": round(min_trl, 1) if math.isfinite(min_trl) else None,
        "closed_roundtrips": int(closed_roundtrips) if closed_roundtrips is not None else None,
        "min_roundtrips_required": int(min_roundtrips),
        "insufficient_trades_guard": bool(insufficient_trades_guard),
        "underpowered_track_record": underpowered,
    }


def compute_effective_trials_corr(return_matrix: np.ndarray | None) -> float:
    """Compute Eigenvalue Participation Ratio effective independent trials `N_eff_corr` in `[1.0, N]`.

    Given a `(T, N)` matrix of aligned trial return vectors, computes the correlation matrix `C`
    (gracefully handling constant columns) and returns `PR = (sum(lambda))^2 / sum(lambda^2)`,
    clamped strictly to `[1.0, float(N)]`.
    """
    if return_matrix is None:
        return 1.0
    mat = np.asarray(return_matrix, dtype=float)
    if mat.ndim != 2:
        return 1.0
    t_len, n_cols = mat.shape
    if n_cols <= 1 or t_len < 3:
        return 1.0

    clean = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    stds = np.std(clean, axis=0, ddof=1)
    corr = np.eye(n_cols, dtype=float)
    nz = stds > 1e-12
    if nz.sum() >= 2:
        sub = clean[:, nz]
        sub_corr = np.corrcoef(sub, rowvar=False)
        sub_corr = np.nan_to_num(sub_corr, nan=0.0, posinf=1.0, neginf=-1.0)
        sub_corr = np.clip(sub_corr, -1.0, 1.0)
        np.fill_diagonal(sub_corr, 1.0)
        nz_idx = np.flatnonzero(nz)
        corr[np.ix_(nz_idx, nz_idx)] = sub_corr

    # Identical zero-variance columns correlate 1.0 with each other
    z_idx = np.flatnonzero(~nz)
    if len(z_idx) >= 2:
        for a in z_idx:
            for b in z_idx:
                if a != b and np.allclose(clean[:, a], clean[:, b], atol=1e-12):
                    corr[a, b] = 1.0

    corr = 0.5 * (corr + corr.T)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    denom = float(np.sum(eigvals**2))
    if denom <= 1e-12:
        return 1.0
    pr = float((np.sum(eigvals) ** 2) / denom)
    return float(np.clip(pr, 1.0, float(n_cols)))


def compute_dual_bound_dsr(
    returns: np.ndarray,
    trial_sharpes: list[float] | None = None,
    return_matrix: np.ndarray | None = None,
    n_raw_override: int | None = None,
    alpha: float = 0.05,
    rf_annual_pct: float = 4.0,
    closed_roundtrips: int | None = None,
    min_roundtrips: int = 10,
) -> dict[str, Any]:
    """Compute dual-bound Lo(2002) HAC-DSR & HAC-MinTRL under BOTH conservative `N_raw` and correlated `N_eff_corr`.

    Enforces: `1.0 <= N_eff_corr <= N_raw` and `sr_star(N_raw) >= sr_star(N_eff_corr) >= sr_star(1) == 0.0`.
    """
    trials = [float(x) for x in (trial_sharpes or []) if np.isfinite(x)]
    n_raw = max(1, int(n_raw_override)) if n_raw_override is not None else max(1, len(trials))
    if return_matrix is not None and np.asarray(return_matrix).ndim == 2 and np.asarray(return_matrix).shape[1] >= 2:
        n_eff_corr = min(float(n_raw), compute_effective_trials_corr(return_matrix))
    else:
        n_eff_corr = float(n_raw)
    n_eff_corr = max(1.0, min(float(n_raw), float(n_eff_corr)))

    res_raw = compute_dsr_and_mintrl(
        returns,
        trial_sharpes=trials or None,
        n_eff_override=float(n_raw),
        alpha=alpha,
        rf_annual_pct=rf_annual_pct,
        closed_roundtrips=closed_roundtrips,
        min_roundtrips=min_roundtrips,
    )
    res_eff = compute_dsr_and_mintrl(
        returns,
        trial_sharpes=trials or None,
        n_eff_override=float(n_eff_corr),
        alpha=alpha,
        rf_annual_pct=rf_annual_pct,
        closed_roundtrips=closed_roundtrips,
        min_roundtrips=min_roundtrips,
    )
    if res_raw.get("status") != "OK":
        return {
            "status": res_raw.get("status", "INSUFFICIENT_OBSERVATIONS"),
            "T": int(res_raw.get("T", len(returns))),
            "rf_annual_pct": round(float(rf_annual_pct), 4),
            "n_raw": int(n_raw),
            "n_eff_corr": round(float(n_eff_corr), 4),
            "sr_star_n_raw": 0.0,
            "sr_star_n_eff_corr": 0.0,
            "dsr_iid_n_raw": 0.5,
            "dsr_hac_n_raw": 0.5,
            "dsr_conservative_n_raw": 0.5,
            "dsr_iid_n_eff_corr": 0.5,
            "dsr_hac_n_eff_corr": 0.5,
            "dsr_conservative_n_eff_corr": 0.5,
            "min_trl_n_raw": None,
            "min_trl_n_eff_corr": None,
            "min_trl_hac_n_raw": None,
            "min_trl_hac_n_eff_corr": None,
            "closed_roundtrips": int(closed_roundtrips) if closed_roundtrips is not None else None,
            "insufficient_trades_guard": bool((closed_roundtrips is not None) and (int(closed_roundtrips) < int(min_roundtrips))),
            "underpowered_track_record": True,
        }

    return {
        "status": "OK",
        "T": int(res_raw["T"]),
        "rf_annual_pct": round(float(rf_annual_pct), 4),
        "sr_native": float(res_raw["sr_native"]),
        "sr_ann_365": float(res_raw["sr_ann_365"]),
        "n_raw": int(n_raw),
        "n_eff_corr": round(float(n_eff_corr), 4),
        "sr_star_n_raw": float(res_raw["sr_star_hurdle"]),
        "sr_star_n_eff_corr": float(res_eff["sr_star_hurdle"]),
        "dsr_iid_n_raw": float(res_raw["dsr_iid"]),
        "dsr_hac_n_raw": float(res_raw["dsr_hac"]),
        "dsr_conservative_n_raw": float(res_raw["dsr_conservative"]),
        "dsr_iid_n_eff_corr": float(res_eff["dsr_iid"]),
        "dsr_hac_n_eff_corr": float(res_eff["dsr_hac"]),
        "dsr_conservative_n_eff_corr": float(res_eff["dsr_conservative"]),
        "min_trl_n_raw": res_raw["min_trl_periods"],
        "min_trl_n_eff_corr": res_eff["min_trl_periods"],
        "min_trl_hac_n_raw": res_raw["min_trl_hac_periods"],
        "min_trl_hac_n_eff_corr": res_eff["min_trl_hac_periods"],
        "closed_roundtrips": res_raw["closed_roundtrips"],
        "insufficient_trades_guard": bool(res_raw["insufficient_trades_guard"]),
        "underpowered_track_record": bool(res_raw["underpowered_track_record"]),
    }


def masters_dual_stream_bar_shuffle(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Timothy Masters (2018) dual-stream log-OHLC permutation preserving bar geometry & total drift."""
    rng = np.random.default_rng(seed)
    o = np.log(np.maximum(df["open"].to_numpy(dtype=float), 1e-12))
    h = np.log(np.maximum(df["high"].to_numpy(dtype=float), 1e-12))
    l = np.log(np.maximum(df["low"].to_numpy(dtype=float), 1e-12))
    c = np.log(np.maximum(df["close"].to_numpy(dtype=float), 1e-12))
    n = len(df)
    if n < 4:
        return df.copy()

    gaps = o[1:] - c[:-1]
    u = h[1:] - o[1:]
    d = l[1:] - o[1:]
    cc = c[1:] - o[1:]

    p_gap = rng.permutation(len(gaps))
    p_bar = rng.permutation(len(u))

    no = np.empty(n)
    nh = np.empty(n)
    nl = np.empty(n)
    nc = np.empty(n)
    no[0], nh[0], nl[0], nc[0] = o[0], h[0], l[0], c[0]
    for i in range(1, n):
        no[i] = nc[i - 1] + gaps[p_gap[i - 1]]
        idx = p_bar[i - 1]
        nh[i] = no[i] + u[idx]
        nl[i] = no[i] + d[idx]
        nc[i] = no[i] + cc[idx]

    out = df.copy()
    out["open"] = np.exp(no)
    out["high"] = np.exp(nh)
    out["low"] = np.exp(nl)
    out["close"] = np.exp(nc)
    return out


class TrialLedger:
    """Append-only hash-chained trial ledger (`trial_ledger.jsonl`) with `fcntl.flock` + split filtering."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.returns_path = self.path.parent / "trial_returns.json"
        self.lock_path = self.path.with_suffix(".lock")

    @contextmanager
    def _file_lock(self) -> Iterator[None]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lfh:
            if fcntl is not None:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _last_hash(self) -> str:
        if not self.path.exists():
            return "GENESIS"
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return "GENESIS"
        return str(json.loads(lines[-1]).get("entry_hash", "GENESIS"))

    def _persist_trial_returns(self, entry_hash: str, daily_returns: list[float] | dict[str, float]) -> None:
        store: dict[str, Any] = {}
        if self.returns_path.exists():
            try:
                loaded = json.loads(self.returns_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    store = loaded
            except Exception:
                store = {}
        if isinstance(daily_returns, dict):
            store[entry_hash] = {str(k): round(float(v), 7) for k, v in daily_returns.items() if np.isfinite(float(v))}
        else:
            store[entry_hash] = [round(float(v), 7) if np.isfinite(float(v)) else 0.0 for v in daily_returns]
        self.returns_path.write_text(json.dumps(store, separators=(",", ":")), encoding="utf-8")

    def append(
        self,
        trial_name: str,
        rule_family: str,
        split: str,
        T: int,
        sr_native: float,
        skew: float = 0.0,
        kurt_raw: float = 3.0,
        extra: dict[str, Any] | None = None,
        daily_returns: list[float] | dict[str, float] | None = None,
    ) -> dict[str, Any]:
        with self._file_lock():
            parent = self._last_hash()
            payload = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "parent_hash": parent,
                "trial_name": trial_name,
                "rule_family": rule_family,
                "split": str(split or "dev").strip().lower(),
                "T": T,
                "sr_native": round(float(sr_native), 6),
                "skew": round(float(skew), 4),
                "kurt_raw": round(float(kurt_raw), 4),
                "extra": extra or {},
            }
            entry_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
            payload["entry_hash"] = entry_hash
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
                fh.flush()
            if daily_returns is not None and len(daily_returns) > 0:
                self._persist_trial_returns(entry_hash, daily_returns)
            return payload

    def read_all(self, split: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if split is None:
            return rows
        want = str(split).strip().lower()
        if want == "virgin":
            return [r for r in rows if str(r.get("split") or "").strip().lower().startswith("virgin")]
        return [r for r in rows if str(r.get("split") or "").strip().lower() == want]

    def verify_hash_chain(self) -> bool:
        rows = self.read_all()
        expected_parent = "GENESIS"
        for row in rows:
            if row.get("parent_hash") != expected_parent:
                return False
            recorded_hash = row.get("entry_hash")
            check_payload = {k: v for k, v in row.items() if k != "entry_hash"}
            recomputed = hashlib.sha256(json.dumps(check_payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]
            if recorded_hash != recomputed:
                return False
            expected_parent = str(recorded_hash)
        return True

    def load_return_matrix(self, split: str | None = None) -> np.ndarray | None:
        if not self.returns_path.exists():
            return None
        try:
            store = json.loads(self.returns_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(store, dict) or len(store) < 2:
            return None

        if split is not None:
            allowed_hashes = {str(r.get("entry_hash")) for r in self.read_all(split=split) if r.get("entry_hash")}
            store = {k: v for k, v in store.items() if k in allowed_hashes}
            if len(store) < 2:
                return None

        dict_entries = [v for v in store.values() if isinstance(v, dict) and v]
        list_entries = [v for v in store.values() if isinstance(v, list) and v]
        if len(dict_entries) >= 2:
            series_list = [pd.Series(d, dtype=float) for d in dict_entries]
            panel = pd.concat(series_list, axis=1, sort=True).fillna(0.0)
            return panel.to_numpy(dtype=float) if len(panel) >= 3 else None
        if len(list_entries) >= 2:
            max_len = max(len(v) for v in list_entries)
            if max_len < 3:
                return None
            cols = []
            for v in list_entries:
                arr = np.zeros(max_len, dtype=float)
                arr[-len(v) :] = np.asarray(v, dtype=float)
                cols.append(arr)
            return np.column_stack(cols)
        return None


def classify_frequency_tier(
    spec_dict: dict[str, Any],
    replication_report_doc: dict[str, Any] | None = None,
    exec_tf: str | None = None,
) -> str:
    """Classify strategy into 4 DEV/Virgin frequency tiers strictly from spec + DEV metrics (zero Virgin peeking!)."""
    rep = replication_report_doc or {}
    tf_raw = (
        exec_tf
        or rep.get("exec_tf")
        or spec_dict.get("timeframe")
        or ""
    )
    tf = str(tf_raw).strip().lower()
    if not tf or tf == "auto":
        bar_sec = (rep.get("warmup") or {}).get("bar_interval_sec")
        if bar_sec is not None:
            bs = float(bar_sec)
            if bs <= 900.0:
                tf = "15m"
            elif bs <= 14_400.0:
                tf = "1h"
            elif bs <= 86_400.0:
                tf = "1d"
            else:
                tf = "1w"

    kp_all = spec_dict.get("kernel_params") or {}
    cta_kp = kp_all.get("asymmetric_cta") or {}
    xs_kp = kp_all.get("cross_sectional_rotational") or {}

    if tf in ("1w", "1mth", "1mo", "monthly", "month"):
        return "monthly_macro"
    if tf == "1d":
        rebal_bars = int(cta_kp.get("rebalance_every_bars", 1) or 1)
        rebal_hrs = int(xs_kp.get("rebalance_interval_hours", 24) or 24)
        ts_lb = int(cta_kp.get("tsmom_lookback") or 0)
        if rebal_bars >= 20 or rebal_hrs >= 336 or ts_lb >= 90:
            return "monthly_macro"
        return "daily_weekly"
    if tf in ("1m", "3m", "5m", "15m"):
        return "intraday_hf"
    if tf in ("30m", "1h", "2h", "4h", "6h", "12h"):
        return "swing_hourly"
    return "swing_hourly"


def compute_adaptive_split_policy(
    spec_dict: dict[str, Any],
    replication_report_doc: dict[str, Any] | None = None,
    exec_tf: str | None = None,
) -> dict[str, Any]:
    """Derive 4-tier DEV/Virgin split policy & adaptive minimum Virgin days strictly from DEV trade rate."""
    tier = classify_frequency_tier(spec_dict, replication_report_doc=replication_report_doc, exec_tf=exec_tf)
    cfg = FREQUENCY_SPLIT_TIERS[tier]
    base_min_days = int(cfg["base_min_virgin_days"])
    min_trades = int(cfg["min_virgin_trades"])
    rec_dev_days = int(cfg["recommended_min_dev_days"])
    min_exp_pct = float(cfg["min_exposure_pct"])

    rep = replication_report_doc or {}
    win = rep.get("window") or {}
    hl = rep.get("headline") or {}
    dev_eff_days = win.get("effective_eval_days")
    if dev_eff_days is None:
        dev_eff_days = win.get("calendar_days")
    dev_trades = hl.get("closed_roundtrips")
    if dev_trades is None:
        dev_trades = hl.get("trades_count")

    dev_trades_per_day: float | None = None
    adaptive_min_days = base_min_days
    if dev_eff_days is not None and int(dev_eff_days) > 0 and dev_trades is not None and int(dev_trades) > 0:
        dev_trades_per_day = float(dev_trades) / float(dev_eff_days)
        rate_implied = int(math.ceil(float(min_trades) / max(dev_trades_per_day, 1e-6)))
        adaptive_min_days = int(min(730, max(base_min_days, rate_implied)))

    return {
        "tier": tier,
        "label": cfg["label"],
        "recommended_min_dev_days": rec_dev_days,
        "base_min_virgin_days": base_min_days,
        "target_min_virgin_trades": min_trades,
        "min_exposure_pct": min_exp_pct,
        "dev_effective_days": int(dev_eff_days) if dev_eff_days is not None else None,
        "dev_closed_roundtrips": int(dev_trades) if dev_trades is not None else None,
        "dev_trades_per_day": round(dev_trades_per_day, 5) if dev_trades_per_day is not None else None,
        "adaptive_min_virgin_days": int(adaptive_min_days),
    }


def compute_adaptive_mdd_limit(replication_report_doc: dict[str, Any] | None = None) -> float:
    """Adaptively calibrate Virgin Lockbox `max_intraday_mdd_pct` in [-30.0%, -12.0%] from DEV vol & intraday MDD."""
    if not isinstance(replication_report_doc, dict):
        return -12.0
    hl = replication_report_doc.get("headline") or {}
    dev_mdd = hl.get("peak_intraday_mdd_pct")
    dev_vol = hl.get("ann_vol_pct")
    cands = [12.0]
    if dev_mdd is not None and np.isfinite(float(dev_mdd)):
        cands.append(1.25 * abs(float(dev_mdd)))
    if dev_vol is not None and np.isfinite(float(dev_vol)) and float(dev_vol) > 0.0:
        cands.append(0.75 * float(dev_vol))
    budget = min(30.0, max(cands))
    return round(-budget, 2)


def validate_lockbox_freeze_governance(
    spec_dict: dict[str, Any],
    forensics_doc: dict[str, Any] | None = None,
    replication_report_doc: dict[str, Any] | None = None,
    spec_variant: str = "hardened",
    exec_tf: str | None = None,
) -> dict[str, Any]:
    """Audit pre-freeze governance invariants (disabled-sleeve override, Dev ROI > 0, microstructure gate, stability)."""
    block_reasons: list[str] = []
    warnings: list[str] = []
    variant = (spec_variant or "hardened").strip().lower()

    # 1. Direction sleeve gate (never allow hardened_spec to silently re-enable LOW_CONFIDENCE_DISABLED_IN_HARDENED)
    spec_sleeves = spec_dict.get("direction_sleeves") or {}
    obs_sleeves = ((forensics_doc or {}).get("observability") or {}).get("direction_sleeves") or {}
    if variant == "hardened":
        enabled_dirs = [str(d).upper() for d in ((spec_dict.get("hardened_spec") or {}).get("enabled_directions") or [])]
        bad_dirs: list[str] = []
        for d in enabled_dirs:
            s_status = str((spec_sleeves.get(d) or {}).get("status") or "")
            o_status = str((obs_sleeves.get(d) or {}).get("status") or "")
            if s_status == "LOW_CONFIDENCE_DISABLED_IN_HARDENED" or o_status == "LOW_CONFIDENCE_DISABLED_IN_HARDENED":
                if d not in bad_dirs:
                    bad_dirs.append(d)
        if bad_dirs:
            warnings.append("FREEZE_DISABLED_SLEEVE_OVERRIDE")
            block_reasons.append(
                f"FREEZE_DISABLED_SLEEVE_OVERRIDE: hardened_spec.enabled_directions includes "
                f"LOW_CONFIDENCE_DISABLED_IN_HARDENED sleeve(s): {bad_dirs}"
            )

    # 2. Microstructure spread-capture & 4-color feasibility barrier gate (`forensics.json` OR `text_spec` strategy_spec.json)
    institutional_barrier_blocked = False
    if forensics_doc is not None:
        obs_doc = forensics_doc.get("observability") or {}
        if obs_doc.get("microstructure_spread_capture_unreplicable") is True:
            warnings.append("MICROSTRUCTURE_SPREAD_CAPTURE_UNREPLICABLE")
            block_reasons.append(
                "forensics observability.microstructure_spread_capture_unreplicable == True "
                "(sub-bar/L2 spread-capture bot cannot be frozen for coarse OHLCV replication)"
            )

    feas_doc = (forensics_doc.get("feasibility") if forensics_doc is not None else None) or spec_dict.get("feasibility") or {}
    feas_tier = str(feas_doc.get("tier") or "").strip()
    feas_light = str(feas_doc.get("traffic_light") or "").strip().upper()
    raw_bcodes = [str(c).strip() for c in (feas_doc.get("barrier_codes") or []) if str(c).strip()]
    only_tool_gap = bool(raw_bcodes) and all(c in TOOL_PRIMITIVE_GAP_CODES for c in raw_bcodes)

    if feas_tier == "HIGH_INSTITUTIONAL_BARRIER" or feas_light == "RED":
        if only_tool_gap:
            warnings.append("TOOL_PRIMITIVE_GAP_SEPARATED_FROM_RED")
        else:
            institutional_barrier_blocked = True
            if "HIGH_INSTITUTIONAL_BARRIER" not in warnings:
                warnings.append("HIGH_INSTITUTIONAL_BARRIER")
            bcodes = ", ".join(c for c in raw_bcodes if c not in TOOL_PRIMITIVE_GAP_CODES) or "INSTITUTIONAL_BARRIER"
            src_lbl = "forensics" if (forensics_doc is not None and forensics_doc.get("feasibility")) else "text_spec"
            block_reasons.append(
                f"{src_lbl} feasibility.tier == HIGH_INSTITUTIONAL_BARRIER ({bcodes}): "
                "cannot freeze strategy requiring unavailable institutional L2/options/rebate/paid-feed infrastructure "
                "without --force-override-governance"
            )
    elif feas_tier == "REJECTED_DISCRETIONARY" or feas_light == "BLACK":
        institutional_barrier_blocked = True
        if "REJECTED_DISCRETIONARY" not in warnings:
            warnings.append("REJECTED_DISCRETIONARY")
        bcodes = ", ".join(raw_bcodes) or "DISCRETIONARY_OR_UNOBSERVABLE_STRATEGY"
        src_lbl = "forensics" if (forensics_doc is not None and forensics_doc.get("feasibility")) else "text_spec"
        block_reasons.append(
            f"{src_lbl} feasibility.tier == REJECTED_DISCRETIONARY ({bcodes}): "
            "cannot freeze discretionary/vague strategy without deterministic rules"
        )

    # 3. Dev replication ROI, underpowered track record, 4-tier DEV window & quarterly stability gate
    split_policy = compute_adaptive_split_policy(
        spec_dict, replication_report_doc=replication_report_doc, exec_tf=exec_tf
    )
    if replication_report_doc is not None:
        roi_pct = (replication_report_doc.get("headline") or {}).get("roi_pct")
        if roi_pct is not None and float(roi_pct) <= 0.0:
            block_reasons.append(f"replication_report headline.roi_pct={float(roi_pct):.4f}% <= 0.0%")
        if (replication_report_doc.get("dsr") or {}).get("underpowered_track_record") is True:
            block_reasons.append("replication_report dsr.underpowered_track_record == True")
        dev_eff_days = split_policy.get("dev_effective_days")
        rec_dev_days = int(split_policy["recommended_min_dev_days"])
        if dev_eff_days is not None and int(dev_eff_days) < rec_dev_days:
            warnings.append("DEV_WINDOW_SHORTER_THAN_TIER_MIN")
            block_reasons.append(
                f"DEV effective_eval_days={int(dev_eff_days)} < {rec_dev_days}d minimum for tier `{split_policy['tier']}`"
            )
        q_list = replication_report_doc.get("quarterly_stability") or []
        if q_list:
            pos_q_ratio = sum(1 for q in q_list if float(q.get("roi_pct", 0.0)) > 0.0) / len(q_list)
            if pos_q_ratio < 0.60:
                block_reasons.append(f"positive_quarters_ratio={pos_q_ratio:.2f} < 0.60")
    elif forensics_doc is not None:
        if (forensics_doc.get("dsr") or {}).get("underpowered_track_record") is True:
            block_reasons.append("forensics dsr.underpowered_track_record == True")

    return {
        "ok": len(block_reasons) == 0,
        "block_reasons": block_reasons,
        "warnings": warnings,
        "institutional_barrier_blocked": institutional_barrier_blocked,
        "split_policy": split_policy,
    }


def freeze_virgin_lockbox(
    out_dir: str | Path,
    spec_dict: dict[str, Any],
    data_sha256: str,
    pass_criteria: dict[str, Any] | None = None,
    virgin_start_ts_ms: int | None = None,
    underpowered_research_freeze: bool = False,
    governance_warnings: list[str] | None = None,
    universe_top_n: int | None = None,
    replication_report_doc: dict[str, Any] | None = None,
    mode: str | None = None,
    exec_tf: str | None = None,
    rf_annual_pct: float = 4.0,
) -> tuple[Path, Path]:
    """Pre-register and SHA-256 freeze a Virgin Lockbox protocol with adaptive MDD, 4-tier split & mode/tf lock."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    split_policy = compute_adaptive_split_policy(
        spec_dict, replication_report_doc=replication_report_doc, exec_tf=exec_tf
    )
    adaptive_mdd = compute_adaptive_mdd_limit(replication_report_doc)
    criteria = pass_criteria or {
        "rf_annual_pct": float(rf_annual_pct),
        "min_holdout_roi_pct": 0.0,
        "min_holdout_excess_cagr_pct": 0.0,
        "min_holdout_sharpe_ann": 0.5,
        "min_holdout_sharpe_excess_ann": 0.5,
        "min_holdout_calmar_excess": 0.25,
        "max_intraday_mdd_pct": adaptive_mdd,
        "min_holdout_closed_roundtrips": int(split_policy["target_min_virgin_trades"]),
        "min_holdout_exposure_pct": float(split_policy["min_exposure_pct"]),
        "min_holdout_calendar_days": int(split_policy["adaptive_min_virgin_days"]),
        "execution_mode_official": "next_bar_strict_cold_start",
    }
    freeze_doc: dict[str, Any] = {
        "schema": "rea-quant-lockbox/2",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_sha256": data_sha256,
        "frequency_tier": split_policy["tier"],
        "split_policy": split_policy,
        "pass_criteria": criteria,
        "frozen_spec": spec_dict,
    }
    if virgin_start_ts_ms is not None:
        freeze_doc["virgin_start_ts_ms"] = int(virgin_start_ts_ms)
    if universe_top_n is not None:
        freeze_doc["universe_top_n"] = int(universe_top_n)
    if mode is not None and str(mode).strip().lower() not in ("", "auto"):
        freeze_doc["mode"] = str(mode).strip().lower()
    if exec_tf is not None:
        tf_norm = str(exec_tf).strip().lower()
        if tf_norm in VALID_FROZEN_EXEC_TFS:
            freeze_doc["exec_tf"] = tf_norm
    if underpowered_research_freeze:
        freeze_doc["underpowered_research_freeze"] = True
    if governance_warnings:
        freeze_doc["governance_warnings"] = list(governance_warnings)

    canonical = json.dumps(freeze_doc, sort_keys=True, indent=2, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    freeze_path = root / "lockbox_freeze.json"
    sha_path = root / "lockbox_freeze.sha256"
    freeze_path.write_text(canonical, encoding="utf-8")
    sha_path.write_text(f"{digest}  lockbox_freeze.json\n", encoding="utf-8")
    return freeze_path, sha_path


def verify_lockbox_for_eval(out_dir: str | Path) -> dict[str, Any]:
    """Verify SHA-256 integrity of a Virgin Lockbox and refuse execution if already unsealed."""
    root = Path(out_dir)
    freeze_path = root / "lockbox_freeze.json"
    sha_path = root / "lockbox_freeze.sha256"
    lock_file = root / ".lockbox_unsealed.lock"

    if lock_file.exists():
        raise RuntimeError(
            f"Lockbox already unsealed ({lock_file}). Per anti-overfitting discipline, spent lockboxes cannot be re-evaluated."
        )
    if not freeze_path.exists() or not sha_path.exists():
        raise FileNotFoundError("Missing lockbox_freeze.json or lockbox_freeze.sha256 — run freeze first.")

    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(freeze_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch on lockbox_freeze.json! Expected {expected_sha}, got {actual_sha}.")

    doc = json.loads(freeze_path.read_text(encoding="utf-8"))
    doc["_verified_sha256"] = actual_sha
    return doc


def evaluate_virgin_lockbox(
    out_dir: str | Path,
    holdout_metrics: dict[str, Any] | None = None,
    from_report: str | Path | None = None,
) -> dict[str, Any]:
    """One-shot 3-state virgin lockbox evaluation (PASS / INCONCLUSIVE / INCONCLUSIVE_BASIS_PROXY / FAIL)."""
    root = Path(out_dir)
    freeze_path = root / "lockbox_freeze.json"
    sha_path = root / "lockbox_freeze.sha256"
    lock_file = root / ".lockbox_unsealed.lock"

    if lock_file.exists():
        raise RuntimeError(
            f"Lockbox already unsealed ({lock_file}). Per anti-overfitting discipline, spent lockboxes cannot be re-evaluated."
        )
    if not freeze_path.exists() or not sha_path.exists():
        raise FileNotFoundError("Missing lockbox_freeze.json or lockbox_freeze.sha256 — run freeze first.")

    expected_sha = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual_sha = hashlib.sha256(freeze_path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch on lockbox_freeze.json! Expected {expected_sha}, got {actual_sha}.")

    doc = json.loads(freeze_path.read_text(encoding="utf-8"))
    crit = doc["pass_criteria"]
    metrics: dict[str, Any] = dict(holdout_metrics or {})
    report_source: str | None = None

    if from_report is not None:
        rp = Path(from_report)
        if rp.is_dir():
            rp = rp / "replication_report.json"
        if not rp.exists():
            raise FileNotFoundError(f"Replication report not found: {rp}")
        rep = json.loads(rp.read_text(encoding="utf-8"))
        if str(rep.get("eval_tag") or "").strip().upper() != "VIRGIN_LOCKBOX":
            raise ValueError(
                f"--from-report requires eval_tag=='VIRGIN_LOCKBOX', got {rep.get('eval_tag')!r}"
            )
        rep_sha = str(rep.get("lockbox_freeze_sha256") or "").strip()
        if rep_sha != actual_sha:
            raise ValueError(
                f"--from-report lockbox_freeze_sha256 mismatch! Report has {rep_sha!r}, expected {actual_sha!r}"
            )
        hl = rep.get("headline") or {}
        win = rep.get("window") or {}
        metrics = {
            "roi_pct": float(hl.get("roi_pct", -999.0)),
            "cagr_pct": hl.get("cagr_pct"),
            "excess_cagr_pct": hl.get("excess_cagr_pct"),
            "sharpe_ann": float(hl.get("sharpe_ann", -999.0)),
            "sharpe_excess_ann": hl.get("sharpe_excess_ann"),
            "sharpe_log_excess_ann": hl.get("sharpe_log_excess_ann"),
            "calmar_excess": hl.get("calmar_excess"),
            "max_drawdown_pct": float(hl.get("peak_intraday_mdd_pct", hl.get("realized_mdd_pct", -999.0))),
            "realized_mdd_pct": hl.get("realized_mdd_pct"),
            "ann_vol_pct": hl.get("ann_vol_pct"),
            "trades_count": hl.get("trades_count"),
            "closed_roundtrips": hl.get("closed_roundtrips"),
            "active_days": hl.get("active_days"),
            "exposure_pct": hl.get("exposure_pct"),
            "effective_eval_days": win.get("effective_eval_days", win.get("calendar_days")),
            "kernel": rep.get("kernel"),
            "warnings": list(rep.get("warnings") or []),
            "rf_annual_pct": hl.get("rf_annual_pct", crit.get("rf_annual_pct", 4.0)),
        }
        report_source = str(rp)

    roi = float(metrics.get("roi_pct", -999.0))
    sharpe = float(metrics.get("sharpe_ann", -999.0))
    mdd = float(metrics.get("max_drawdown_pct", -999.0))
    if not math.isfinite(roi) or not math.isfinite(sharpe):
        raise ValueError(f"roi_pct and sharpe_ann must be finite numbers, got roi={roi!r}, sharpe={sharpe!r}")
    if not math.isfinite(mdd) or mdd > 0.0:
        raise ValueError(
            f"max_drawdown_pct must be <= 0.0 (negative drawdown convention, e.g. -8.5), got {mdd!r}"
        )

    excess_cagr = metrics.get("excess_cagr_pct")
    sharpe_excess = metrics.get("sharpe_excess_ann")
    calmar_excess = metrics.get("calmar_excess")
    closed_rt = metrics.get("closed_roundtrips")
    if closed_rt is None and "trades_count" in metrics and metrics["trades_count"] is not None:
        closed_rt = int(metrics["trades_count"])
    exposure_pct = metrics.get("exposure_pct")
    warnings_list = [str(w) for w in (metrics.get("warnings") or [])]
    kernel_name = str(metrics.get("kernel") or (doc.get("frozen_spec") or {}).get("archetype") or "").strip().lower()
    is_basis_proxy = (
        kernel_name in ("funding_carry", "funding_carry_arb")
        and "SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED" in warnings_list
    )

    max_mdd_lim = float(crit.get("max_intraday_mdd_pct", -12.0))
    min_roi = float(crit.get("min_holdout_roi_pct", 0.0))
    min_ex_cagr = float(crit.get("min_holdout_excess_cagr_pct", 0.0))
    min_sr = float(crit.get("min_holdout_sharpe_ann", 0.5))
    min_sr_ex = float(crit.get("min_holdout_sharpe_excess_ann", min_sr))
    min_calmar = float(crit.get("min_holdout_calmar_excess", 0.25))
    min_rt = int(crit.get("min_holdout_closed_roundtrips", 10))
    min_exp = float(crit.get("min_holdout_exposure_pct", 10.0))
    min_cal_days = int(crit.get("min_holdout_calendar_days", 0) or 0)
    eff_eval_days = metrics.get("effective_eval_days")

    mdd_pass = mdd >= max_mdd_lim
    catastrophic_loss = roi <= -5.0
    roi_pass = roi > min_roi
    excess_cagr_pass = (float(excess_cagr) > min_ex_cagr) if excess_cagr is not None else roi_pass
    sharpe_pass = (float(sharpe_excess) >= min_sr_ex) if sharpe_excess is not None else (sharpe >= min_sr)
    calmar_pass = (float(calmar_excess) >= min_calmar) if calmar_excess is not None else True

    is_continuous_carry = kernel_name in ("funding_carry", "funding_carry_arb")
    exposure_sufficient: bool | None = (float(exposure_pct) >= min_exp) if exposure_pct is not None else None
    window_sufficient: bool | None = (
        (int(eff_eval_days) >= min_cal_days) if (eff_eval_days is not None and min_cal_days > 0) else None
    )
    if is_continuous_carry and exposure_sufficient is True:
        # Continuous delta-neutral carry strategies minimize churn; holding legs through end_of_window is valid exposure!
        trades_sufficient: bool | None = True
    else:
        trades_sufficient = (int(closed_rt) >= min_rt) if closed_rt is not None else None
    sample_pass = (
        (trades_sufficient is not False)
        and (exposure_sufficient is not False)
        and (window_sufficient is not False)
    )

    reasons: list[str] = []
    if not mdd_pass:
        reasons.append(f"MDD {mdd:.2f}% breached limit {max_mdd_lim:.2f}%")
    if catastrophic_loss:
        reasons.append(f"Catastrophic holdout loss ROI={roi:.2f}% <= -5.0%")

    if (not mdd_pass) or catastrophic_loss:
        verdict = "FAIL"
    elif not sample_pass:
        verdict = "INCONCLUSIVE"
        if window_sufficient is False:
            reasons.append(
                f"Insufficient Virgin holdout window: effective_eval_days={int(eff_eval_days)} < {min_cal_days}d minimum"
            )
        if trades_sufficient is False:
            reasons.append(f"Insufficient sample: closed_roundtrips={closed_rt} < {min_rt}")
        if exposure_sufficient is False:
            reasons.append(f"Insufficient market exposure: exposure_pct={float(exposure_pct):.1f}% < {min_exp:.1f}%")
    elif not (roi_pass and excess_cagr_pass and sharpe_pass and calmar_pass):
        verdict = "FAIL"
        if not roi_pass:
            reasons.append(f"ROI {roi:.2f}% <= {min_roi:.2f}%")
        if not excess_cagr_pass:
            reasons.append(f"Excess CAGR {float(excess_cagr):.2f}% <= {min_ex_cagr:.2f}%")
        if not sharpe_pass:
            sr_val = float(sharpe_excess) if sharpe_excess is not None else sharpe
            reasons.append(f"Sharpe {sr_val:.2f} < {min_sr_ex:.2f}")
        if not calmar_pass:
            reasons.append(f"Calmar(excess) {float(calmar_excess):.2f} < {min_calmar:.2f}")
    elif is_basis_proxy:
        verdict = "INCONCLUSIVE_BASIS_PROXY"
        reasons.append("funding_carry lacks real Spot OHLC feed (SPOT_PERP_BASIS_PROXY_NO_SEPARATE_SPOT_FEED); capped at INCONCLUSIVE_BASIS_PROXY")
    else:
        verdict = "PASS"

    checks: dict[str, Any] = {
        "roi_pass": roi_pass,
        "excess_cagr_pass": excess_cagr_pass,
        "sharpe_pass": sharpe_pass,
        "calmar_pass": calmar_pass,
        "mdd_pass": mdd_pass,
        "sample_pass": sample_pass,
        "window_sufficient": window_sufficient,
        "trades_sufficient": trades_sufficient,
        "exposure_sufficient": exposure_sufficient,
        "basis_proxy_capped": is_basis_proxy,
    }
    result = {
        "verdict": verdict,
        "verdict_reasons": reasons,
        "unsealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_sha256_verified": actual_sha,
        "from_report": report_source,
        "criteria": crit,
        "observed_holdout_metrics": metrics,
        "checks": checks,
    }
    lock_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    (root / "lockbox_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def compute_batch_dsr(
    audit_root: str | Path,
    split: str = "dev",
    rf_annual_pct: float = 4.0,
    alpha: float = 0.05,
    write_json: bool = True,
) -> dict[str, Any]:
    """Compute batch-level multiple-testing N_raw, N_eff_corr, SR* & HAC-DSR across all strategies in `audit_root`."""
    root = Path(audit_root)
    split_norm = str(split or "dev").strip().lower()
    is_vir = split_norm.startswith("virgin")
    rep_subdir = "rep_virgin" if is_vir else "rep_dev"
    rf_daily = ((1.0 + float(rf_annual_pct) / 100.0) ** (1.0 / 365.0) - 1.0) if (1.0 + float(rf_annual_pct) / 100.0) > 0.0 else 0.0

    series_by_slug: dict[str, pd.Series] = {}
    meta_by_slug: dict[str, dict[str, Any]] = {}
    total_raw_trials = 0

    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        # Gather raw trial counts from unified root or per-split trial_ledger.jsonl
        tl_root = sub / "trial_ledger.jsonl"
        tl_sub = sub / rep_subdir / "trial_ledger.jsonl"
        tl_path = tl_root if tl_root.exists() else (tl_sub if tl_sub.exists() else None)
        n_slug_trials = 0
        if tl_path is not None:
            tl = TrialLedger(tl_path)
            rows = tl.read_all(split=split_norm)
            if not rows and tl_path == tl_sub:
                rows = tl.read_all()
            n_slug_trials = len(rows)

        csv_p = sub / rep_subdir / "daily_mtm_equity.csv"
        if not csv_p.exists() and not is_vir:
            alt = sub / "replication" / "daily_mtm_equity.csv"
            if alt.exists():
                csv_p = alt
        if not csv_p.exists():
            continue
        try:
            ddf = pd.read_csv(csv_p)
        except Exception:
            continue
        if ddf.empty or "date_utc" not in ddf.columns or "daily_mtm_ret" not in ddf.columns:
            continue
        if "is_warmup" in ddf.columns:
            ddf = ddf[~ddf["is_warmup"].astype(bool)]
        if len(ddf) < 6:
            continue

        ser = pd.Series(
            pd.to_numeric(ddf["daily_mtm_ret"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
            index=ddf["date_utc"].astype(str).to_list(),
        )
        ser = ser[~ser.index.duplicated(keep="last")]
        ex = ser.to_numpy(dtype=float) - rf_daily
        sd = float(np.std(ex, ddof=1))
        sr_nat = float(np.mean(ex) / sd) if sd > 1e-12 else 0.0
        ann_vol_pct = float(sd * math.sqrt(365.0) * 100.0) if np.isfinite(sd) else 0.0

        closed_rt: int | None = None
        rp = csv_p.parent / "replication_report.json"
        kernel_nm = None
        if rp.exists():
            try:
                rdoc = json.loads(rp.read_text(encoding="utf-8"))
                hl = rdoc.get("headline") or {}
                closed_rt = hl.get("closed_roundtrips")
                if closed_rt is None:
                    closed_rt = hl.get("trades_count")
                kernel_nm = rdoc.get("kernel")
            except Exception:
                pass

        series_by_slug[sub.name] = ser
        total_raw_trials += max(1, n_slug_trials)
        meta_by_slug[sub.name] = {
            "slug": sub.name,
            "kernel": kernel_nm,
            "T": int(len(ser)),
            "ann_vol_pct": round(ann_vol_pct, 4),
            "sr_native_excess": round(sr_nat, 5),
            "sr_ann_excess": round(sr_nat * math.sqrt(365.0), 4),
            "closed_roundtrips": int(closed_rt) if closed_rt is not None else None,
            "trials_logged": max(1, n_slug_trials),
        }

    n_strategies = len(series_by_slug)
    if n_strategies == 0:
        out_empty = {
            "schema": "rea-quant-batch-dsr/1",
            "audit_root": str(root),
            "split": split_norm,
            "rf_annual_pct": float(rf_annual_pct),
            "n_strategies": 0,
            "n_raw": 0,
            "n_eff_corr": 0.0,
            "sr_star_native_n_raw": 0.0,
            "sr_star_ann_n_raw": 0.0,
            "sr_star_native_n_eff_corr": 0.0,
            "sr_star_ann_n_eff_corr": 0.0,
            "survivors_dsr95_n_eff": 0,
            "survivors_dsr95_n_raw": 0,
            "strategies": [],
        }
        if write_json:
            (root / "batch_dsr.json").write_text(json.dumps(out_empty, indent=2, ensure_ascii=False), encoding="utf-8")
        return out_empty

    panel = pd.concat(series_by_slug, axis=1, sort=True).fillna(0.0)
    ret_mat = panel.to_numpy(dtype=float)
    n_raw = max(n_strategies, total_raw_trials)
    n_eff_corr = compute_effective_trials_corr(ret_mat) if n_strategies >= 2 else 1.0
    n_eff_corr = max(1.0, min(float(n_raw), float(n_eff_corr)))
    # Exclude degenerate near-zero-vol series (<0.5% ann vol, where -Rf/sigma explodes) from cross-trial SR dispersion,
    # bound native daily SR to [-0.35, 0.35] (~+/-6.7 ann), and apply 3-MAD Winsorization when dispersion is non-degenerate.
    non_degen_sr = [
        float(m["sr_native_excess"])
        for m in meta_by_slug.values()
        if float(m.get("ann_vol_pct") or 0.0) >= 0.5 and np.isfinite(float(m["sr_native_excess"]))
    ]
    sr_pool = np.asarray(non_degen_sr, dtype=float)
    if len(sr_pool) >= 2:
        sr_pool = np.clip(sr_pool, -0.35, 0.35)
        if len(sr_pool) >= 4:
            med_sr = float(np.median(sr_pool))
            mad_sr = float(np.median(np.abs(sr_pool - med_sr))) * 1.4826
            if mad_sr > 1e-9:
                sr_pool = np.clip(sr_pool, med_sr - 3.0 * mad_sr, med_sr + 3.0 * mad_sr)
        all_sr_nat = sr_pool.tolist()
    else:
        # Fall back cleanly to theoretical 1/(T-1) variance floor inside compute_dsr_and_mintrl
        all_sr_nat = []

    results_list: list[dict[str, Any]] = []
    sr_star_raw_list: list[float] = []
    sr_star_eff_list: list[float] = []
    for slug, ser in series_by_slug.items():
        m = meta_by_slug[slug]
        dual = compute_dual_bound_dsr(
            ser.to_numpy(dtype=float),
            trial_sharpes=all_sr_nat,
            return_matrix=ret_mat,
            n_raw_override=n_raw,
            alpha=alpha,
            rf_annual_pct=rf_annual_pct,
            closed_roundtrips=m["closed_roundtrips"],
        )
        if dual.get("status") == "OK":
            sr_star_raw_list.append(float(dual["sr_star_n_raw"]))
            sr_star_eff_list.append(float(dual["sr_star_n_eff_corr"]))
        results_list.append(
            {
                **m,
                "batch_dsr_n_raw": dual.get("dsr_conservative_n_raw"),
                "batch_dsr_n_eff_corr": dual.get("dsr_conservative_n_eff_corr"),
                "batch_min_trl_hac_n_eff": dual.get("min_trl_hac_n_eff_corr"),
                "batch_sr_star_n_raw": dual.get("sr_star_n_raw"),
                "batch_sr_star_n_eff_corr": dual.get("sr_star_n_eff_corr"),
                "underpowered": dual.get("underpowered_track_record"),
            }
        )

    results_list.sort(key=lambda r: (float(r.get("batch_dsr_n_eff_corr") or -1.0), float(r["sr_ann_excess"])), reverse=True)
    med_star_raw = float(np.median(sr_star_raw_list)) if sr_star_raw_list else 0.0
    med_star_eff = float(np.median(sr_star_eff_list)) if sr_star_eff_list else 0.0

    batch_doc = {
        "schema": "rea-quant-batch-dsr/1",
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_root": str(root),
        "split": split_norm,
        "rf_annual_pct": round(float(rf_annual_pct), 4),
        "n_strategies": int(n_strategies),
        "n_raw": int(n_raw),
        "n_eff_corr": round(float(n_eff_corr), 4),
        "sr_star_native_n_raw": round(med_star_raw, 5),
        "sr_star_ann_n_raw": round(med_star_raw * math.sqrt(365.0), 4),
        "sr_star_native_n_eff_corr": round(med_star_eff, 5),
        "sr_star_ann_n_eff_corr": round(med_star_eff * math.sqrt(365.0), 4),
        "survivors_dsr95_n_eff": sum(1 for r in results_list if (r.get("batch_dsr_n_eff_corr") or 0.0) >= 0.95),
        "survivors_dsr95_n_raw": sum(1 for r in results_list if (r.get("batch_dsr_n_raw") or 0.0) >= 0.95),
        "strategies": results_list,
    }
    if write_json:
        (root / "batch_dsr.json").write_text(json.dumps(batch_doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return batch_doc
