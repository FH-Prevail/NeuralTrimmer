"""GIFT-Eval metrics (same formulas as gluonts.ev) plus paired comparisons with standard errors.

CRPS here is GIFT-Eval's "mean_weighted_sum_quantile_loss": for each quantile level q,
    sum_{series,t} 2*|(y - f_q) * (1{y <= f_q} - q)|  /  sum_{series,t} |y|
averaged over q = 0.1 ... 0.9.  MASE is the mean over series and steps of |y - median| / seasonal_error,
with seasonal_error = mean |x_t - x_{t-m}| over the input history (m = 1 for yearly data).
WAPE is GIFT-Eval's "ND[0.5]": sum |y - median| / sum |y| over all series and steps, i.e. the q = 0.5 term of the
CRPS sum (point accuracy only, series weighted by size).
"""
from __future__ import annotations

import numpy as np

QUANTILES = np.arange(1, 10) / 10.0


def seasonal_error(history: np.ndarray, m: int = 1) -> float:
    h = np.asarray(history, dtype=np.float64)
    if len(h) <= m:
        return np.nan
    return float(np.mean(np.abs(h[m:] - h[:-m])))


def per_series(y: np.ndarray, q: np.ndarray, scale: np.ndarray) -> dict[str, np.ndarray]:
    """y: (n, h) truth; q: (n, h, 9) quantile forecasts (0.1..0.9); scale: (n,) seasonal errors.

    Returns per-series pieces whose sums give the dataset metrics exactly.
    """
    y = np.asarray(y, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    lev = QUANTILES[None, None, :]
    ql = 2.0 * np.abs((y[..., None] - q) * ((y[..., None] <= q).astype(np.float64) - lev))  # (n,h,9)
    med = q[..., 4]
    ae = np.abs(y - med)
    with np.errstate(divide="ignore", invalid="ignore"):
        mase_i = np.mean(ae / scale[:, None], axis=1)
    return {
        "ql_sum": ql.sum(axis=1).mean(axis=1),     # (n,) quantile loss summed over steps, averaged over q
        "abs_y": np.abs(y).sum(axis=1),             # (n,)
        "mase": mase_i,                             # (n,)
        "ae_sum": ae.sum(axis=1),
    }


def summarize(ps: dict[str, np.ndarray]) -> dict[str, float]:
    ok = np.isfinite(ps["mase"])
    return {
        "crps": float(ps["ql_sum"].sum() / ps["abs_y"].sum()),
        "mase": float(np.mean(ps["mase"][ok])),
        "wape": float(ps["ae_sum"].sum() / ps["abs_y"].sum()),
        "n": int(len(ps["ql_sum"])),
    }


def paired(ps_new: dict, ps_ref: dict) -> dict[str, float]:
    """Edited ('new') minus reference on the same series and windows, with paired standard errors.

    Negative differences mean the edit is better (both metrics are losses).
    """
    n = len(ps_ref["ql_sum"])
    s = ps_ref["abs_y"].sum()
    d = ps_new["ql_sum"] - ps_ref["ql_sum"]
    crps_ref = ps_ref["ql_sum"].sum() / s
    crps_diff = d.sum() / s
    crps_se = np.sqrt(n) * d.std(ddof=1) / s if n > 1 else np.nan
    ok = np.isfinite(ps_ref["mase"]) & np.isfinite(ps_new["mase"])
    dm = ps_new["mase"][ok] - ps_ref["mase"][ok]
    mase_ref = ps_ref["mase"][ok].mean()
    return {
        "n": int(n),
        "crps_ref": float(crps_ref),
        "crps_new": float(ps_new["ql_sum"].sum() / s),
        "crps_diff": float(crps_diff),
        "crps_diff_se": float(crps_se),
        "crps_rel_change_pct": float(100 * crps_diff / crps_ref),
        "mase_ref": float(mase_ref),
        "mase_new": float(ps_new["mase"][ok].mean()),
        "mase_diff": float(dm.mean()),
        "mase_diff_se": float(dm.std(ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else float("nan"),
        "mase_rel_change_pct": float(100 * dm.mean() / mase_ref),
        "wape_ref": float(ps_ref["ae_sum"].sum() / s),
        "wape_new": float(ps_new["ae_sum"].sum() / s),
        "wape_diff_se": float(np.sqrt(n) * (ps_new["ae_sum"] - ps_ref["ae_sum"]).std(ddof=1) / s) if n > 1 else float("nan"),
        "wape_rel_change_pct": float(100 * (ps_new["ae_sum"].sum() / ps_ref["ae_sum"].sum() - 1)),
        "series_better_crps": int((d < 0).sum()),
        "series_worse_crps": int((d > 0).sum()),
    }
