"""Data-drift utilities.

Numeric features    -> PSI (reference-quantile bins) + two-sample KS test
Categorical features -> PSI (category shares)        + chi-square test
Optional extras     -> e.g. predicted probability (prediction drift)

PSI rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift, >= 0.25 significant drift.
"""
from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4
PSI_WARN = 0.10
PSI_DRIFT = 0.25
LOG_COLUMNS = ["timestamp", "source"]


# ----------------------------------------------------------------------
# Core metrics
# ----------------------------------------------------------------------
def psi(ref_props, cur_props) -> float:
    r = np.clip(np.asarray(ref_props, dtype=float), EPS, None)
    c = np.clip(np.asarray(cur_props, dtype=float), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status_from_psi(value: float, warn: float = PSI_WARN, drift: float = PSI_DRIFT) -> str:
    if np.isnan(value):
        return "No data"
    if value >= drift:
        return "Drift"
    if value >= warn:
        return "Warning"
    return "Stable"


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.2f}"


def _bin_labels(edges: np.ndarray) -> list[str]:
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if np.isinf(lo) and np.isinf(hi):
            labels.append("all values")
        elif np.isinf(lo):
            labels.append(f"< {_fmt(hi)}")
        elif np.isinf(hi):
            labels.append(f"≥ {_fmt(lo)}")
        else:
            labels.append(f"{_fmt(lo)} – {_fmt(hi)}")
    return labels


def _quantile_edges(ref: np.ndarray, n_bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _bin_counts(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges[1:-1], x, side="right")
    return np.bincount(idx, minlength=len(edges) - 1)


def numeric_drift(ref, cur, n_bins: int = 10) -> dict:
    ref_arr = pd.to_numeric(pd.Series(ref), errors="coerce").dropna().to_numpy(float)
    cur_raw = pd.to_numeric(pd.Series(cur), errors="coerce")
    cur_arr = cur_raw.dropna().to_numpy(float)
    if len(cur_arr) == 0:
        raise ValueError("no valid numeric values in current data")

    edges = _quantile_edges(ref_arr, n_bins)
    ref_props = _bin_counts(ref_arr, edges) / len(ref_arr)
    cur_props = _bin_counts(cur_arr, edges) / len(cur_arr)
    ks = stats.ks_2samp(ref_arr, cur_arr)

    return {
        "kind": "numeric",
        "test": "KS",
        "psi": psi(ref_props, cur_props),
        "stat": float(ks.statistic),
        "p_value": float(ks.pvalue),
        "labels": _bin_labels(edges),
        "ref_props": ref_props,
        "cur_props": cur_props,
        "ref_mean": float(ref_arr.mean()),
        "cur_mean": float(cur_arr.mean()),
        "missing_rate": float(cur_raw.isna().mean()),
        "unseen": [],
    }


def categorical_drift(ref, cur) -> dict:
    ref_s = pd.Series(ref).dropna().astype(str)
    cur_raw = pd.Series(cur)
    cur_s = cur_raw.dropna().astype(str)
    if len(cur_s) == 0:
        raise ValueError("no valid categorical values in current data")

    cats = sorted(set(ref_s) | set(cur_s))
    rc = ref_s.value_counts().reindex(cats, fill_value=0)
    cc = cur_s.value_counts().reindex(cats, fill_value=0)
    ref_props = (rc / rc.sum()).to_numpy()
    cur_props = (cc / cc.sum()).to_numpy()

    try:
        chi = stats.chi2_contingency(np.vstack([rc.to_numpy(), cc.to_numpy()]))
        stat, p_value = float(chi[0]), float(chi[1])
    except ValueError:
        stat, p_value = float("nan"), float("nan")

    return {
        "kind": "categorical",
        "test": "Chi²",
        "psi": psi(ref_props, cur_props),
        "stat": stat,
        "p_value": p_value,
        "labels": cats,
        "ref_props": ref_props,
        "cur_props": cur_props,
        "ref_mean": None,
        "cur_mean": None,
        "missing_rate": float(cur_raw.isna().mean()),
        "unseen": sorted(set(cur_s) - set(ref_s)),
    }


# ----------------------------------------------------------------------
# Full report
# ----------------------------------------------------------------------
def compute_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    extra_numeric: dict[str, tuple] | None = None,
    warn: float = PSI_WARN,
    drift: float = PSI_DRIFT,
    n_bins: int = 10,
):
    """Return (summary DataFrame, {feature: detail dict})."""
    jobs = [(c, ref_df[c], cur_df[c], numeric_drift) for c in num_cols]
    jobs += [(c, ref_df[c], cur_df[c], categorical_drift) for c in cat_cols]
    for name, (r, c) in (extra_numeric or {}).items():
        jobs.append((name, r, c, numeric_drift))

    rows, details = [], {}
    for name, r, c, fn in jobs:
        try:
            d = fn(r, c, n_bins) if fn is numeric_drift else fn(r, c)
        except ValueError:
            rows.append({"Feature": name, "Type": "-", "PSI": np.nan, "Test": "-",
                         "Statistic": np.nan, "p-value": np.nan, "Status": "No data"})
            continue
        details[name] = d
        rows.append({
            "Feature": name,
            "Type": d["kind"],
            "PSI": round(d["psi"], 4),
            "Test": d["test"],
            "Statistic": round(d["stat"], 4),
            "p-value": round(d["p_value"], 4),
            "Status": status_from_psi(d["psi"], warn, drift),
        })
    return pd.DataFrame(rows), details


# ----------------------------------------------------------------------
# Prediction log (the "current" data stream for monitoring)
# ----------------------------------------------------------------------
def append_log(path: str, features: pd.DataFrame, pred, proba, source: str) -> None:
    out = features.reset_index(drop=True).copy()
    out.insert(0, "source", source)
    out.insert(0, "timestamp", datetime.now().isoformat(timespec="seconds"))
    out["predicted_is_major"] = np.asarray(pred).astype(int)
    out["probability_major"] = np.round(np.asarray(proba, dtype=float), 6)
    out.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def read_log(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def clear_log(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)