"""Experimenter-side check (not shown to the agent): is the leaderboard gap visible on practice windows?

Forecasts the last 6 values of every practice history (origin 6) with unedited TimesFM 2.5 and with AutoETS
(statsforecast, the leaderboard's Auto_ETS), and breaks the gap down by context length and category.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuraltrimmer import metrics  # noqa: E402
from neuraltrimmer.data import DATA, HORIZON, load_practice  # noqa: E402
from neuraltrimmer.model import Forecaster  # noqa: E402


def ets_quantiles(contexts: list[np.ndarray]) -> np.ndarray:
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS

    rows = [pd.DataFrame({"unique_id": i, "ds": np.arange(len(c)), "y": c}) for i, c in enumerate(contexts)]
    df = pd.concat(rows, ignore_index=True)
    sf = StatsForecast(models=[AutoETS(season_length=1)], freq=1, n_jobs=-1)
    lv = [20, 40, 60, 80]
    fc = sf.forecast(df=df, h=HORIZON, level=lv).sort_values(["unique_id", "ds"])
    cols = [f"AutoETS-lo-{l}" for l in (80, 60, 40, 20)] + ["AutoETS"] + [f"AutoETS-hi-{l}" for l in (20, 40, 60, 80)]
    q = fc[cols].to_numpy().reshape(len(contexts), HORIZON, 9)
    return np.sort(q, axis=-1)


def main():
    prac = load_practice()
    ctx = [h[:-HORIZON] for h in prac["history"]]
    y = np.stack([h[-HORIZON:] for h in prac["history"]])
    scale = np.array([metrics.seasonal_error(c) for c in ctx])
    t0 = time.time()
    q_tfm = Forecaster().forecast(ctx, HORIZON)
    t1 = time.time()
    q_ets = ets_quantiles(ctx)
    t2 = time.time()
    ps_t = metrics.per_series(y, q_tfm, scale)
    ps_e = metrics.per_series(y, q_ets, scale)
    res = {"windows": len(ctx), "timesfm_seconds": round(t1 - t0, 1), "ets_seconds": round(t2 - t1, 1),
           "timesfm": metrics.summarize(ps_t), "auto_ets": metrics.summarize(ps_e),
           "ets_minus_timesfm": metrics.paired(ps_e, ps_t)}
    lens = np.array([len(c) for c in ctx])
    buckets = {"<=20": lens <= 20, "21-32": (lens > 20) & (lens <= 32), "33-64": (lens > 32) & (lens <= 64), ">64": lens > 64}
    res["by_length"] = {}
    for k, m in buckets.items():
        sub = lambda ps: {a: b[m] for a, b in ps.items()}
        p = metrics.paired(sub(ps_e), sub(ps_t))
        res["by_length"][k] = {"n": p["n"], "crps_timesfm": p["crps_ref"], "crps_ets": p["crps_new"],
                               "mase_timesfm": p["mase_ref"], "mase_ets": p["mase_new"]}
    res["by_category"] = {}
    for c in sorted(prac["category"].unique()):
        m = (prac["category"] == c).to_numpy()
        sub = lambda ps: {a: b[m] for a, b in ps.items()}
        p = metrics.paired(sub(ps_e), sub(ps_t))
        res["by_category"][c] = {"n": p["n"], "crps_timesfm": p["crps_ref"], "crps_ets": p["crps_new"],
                                 "mase_timesfm": p["mase_ref"], "mase_ets": p["mase_new"]}
    # behaviour: forecast slope vs recent slope, and vs what happened
    med_t, med_e = q_tfm[..., 4], q_ets[..., 4]
    last = np.array([c[-1] for c in ctx])
    steps = np.arange(1, HORIZON + 1)
    slope = lambda f: ((f - last[:, None]) / steps).mean(1) / scale
    res["behaviour"] = {
        "mean_scaled_slope_actual": float(np.nanmean(slope(y))),
        "mean_scaled_slope_timesfm": float(np.nanmean(slope(med_t))),
        "mean_scaled_slope_ets": float(np.nanmean(slope(med_e))),
        "median_scaled_bias_timesfm": float(np.nanmedian(((med_t - y) / scale[:, None]).mean(1))),
        "median_scaled_bias_ets": float(np.nanmedian(((med_e - y) / scale[:, None]).mean(1))),
        "coverage_10_90_timesfm": float(((y >= q_tfm[..., 0]) & (y <= q_tfm[..., 8])).mean()),
        "coverage_10_90_ets": float(((y >= q_ets[..., 0]) & (y <= q_ets[..., 8])).mean()),
    }
    out = DATA / "headroom_practice_origin6.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
