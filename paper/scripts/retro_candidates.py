"""Retrospective sealed scores of the Sonnet agent's saved intermediate candidates (experimenter-side, GPU, ~1 min).

The agent kept copies of its candidate edits in runs/s55_max_p50/work/best_k; only the last one was submitted.
The candidates differ in how much information about practice FUTURE values went into their weights, so scoring
them on the sealed test shows what the fitting bought. This was run once, after all results were known
(1 December 2026), and nothing was chosen with it: the submitted edit and every headline number stay as they were.

For each candidate the script
 1. checks that the saved folder really is the candidate the agent tested: the first windows of the forward pass
    in which it was tested are forecast again and compared with the forecasts the forward tool saved then;
 2. scores it on the sealed test with the code path of neuraltrimmer.evaluate (also by history length).
Output: paper/data/sonnet_candidates.csv

Usage: uv run python paper/scripts/retro_candidates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import DATA, RUNS  # noqa: E402

from neuraltrimmer import metrics  # noqa: E402
from neuraltrimmer.data import HORIZON, load_practice, load_sealed  # noqa: E402
from neuraltrimmer.evaluate import load_edit_dir, score  # noqa: E402
from neuraltrimmer.model import Forecaster  # noqa: E402

WORK = RUNS["sonnet"] / "work"
# name, folder, forward pass in which the agent tested it, how target (future) values entered the weights
CANDIDATES = [
    ("v2", "best_1", 6, "none: write direction from the residual stream's natural variation, one strength constant"),
    ("v3a", "best_2", 10, "two constants of the feedback law chosen on practice futures; readouts are probes of input-derived quantities"),
    ("v3b", "best_3", 11, "24 readout coefficients by iterative Huber regression on a target computed from practice futures"),
    ("v4b", "best_4", 26, "readout by closed-form ridge regression (strength 0.1) on a half-and-half mixture of an input-feature oracle and targets computed from practice futures"),
    ("final", "best_5", 39, "readout by closed-form ridge regression (strength 0.03) on targets computed from practice futures alone, more windows, origin weights 1/0.5/0.25; overall strength 0.7 chosen on held-out practice items (submitted)"),
]
CHECK_WINDOWS = 512
LENGTH_BINS = [(0, 32, "le32"), (33, 48, "33to48"), (49, 10 ** 6, "ge49")]


def same_as_tested(fc, prac_hist, folder, k):
    """Largest relative difference between new forecasts of the folder's edit and those saved in forward pass k."""
    f = WORK / f"fwd_{k}" / "forecast_edited.npz"
    if not f.exists():   # the forward tool's saved forecasts are not in the public repository (large)
        return float("nan")
    saved = np.load(f, allow_pickle=True)
    ids, origins, q_saved = saved["item_id"][:CHECK_WINDOWS], saved["origin"][:CHECK_WINDOWS], saved["q"][:CHECK_WINDOWS]
    ctx = [prac_hist[str(i)][: len(prac_hist[str(i)]) - int(o)] for i, o in zip(ids, origins)]
    fc.set_edits(load_edit_dir(WORK / folder, fc.base))
    q = fc.forecast(ctx, HORIZON)
    scale = np.maximum(np.abs(q_saved).max(axis=(1, 2)), 1e-12)
    return float((np.abs(q - q_saved).max(axis=(1, 2)) / scale).max())


def trend_carried(df, q):
    hist = list(df["history"])
    last = np.array([h[-1] for h in hist], dtype=np.float64)
    rs = np.array([(h[-1] - h[-min(len(h), 6)]) / max(1, min(len(h), 6) - 1) for h in hist])
    steps = np.arange(1, HORIZON + 1)
    has = np.abs(rs) > 1e-9 * np.maximum(1.0, np.abs(last))
    f = ((q[..., 4] - last[:, None]) / steps).mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.nanmedian(np.where(has, f / rs, np.nan)))


def main():
    df = load_sealed()
    prac = load_practice()
    prac_hist = {str(i): h for i, h in zip(prac["item_id"], prac["history"])}
    passes = pd.read_csv(DATA / "agent_forward_passes.csv")
    passes = passes[passes["agent"] == "sonnet"].set_index("pass")
    fc = Forecaster()
    q0, ps0 = score(fc, df, None)
    length = np.array([len(h) for h in df["history"]])
    unseen = (df["group"] == "unseen").to_numpy()
    sub = lambda ps, m: {k: v[m] for k, v in ps.items()}
    rows = []
    _, ps_final = score(fc, df, load_edit_dir(WORK / CANDIDATES[-1][1], fc.base))
    for name, folder, k, how in CANDIDATES:
        diff = same_as_tested(fc, prac_hist, folder, k)
        q1, ps1 = score(fc, df, load_edit_dir(WORK / folder, fc.base))
        p = metrics.paired(ps1, ps0)
        vf = metrics.paired(ps1, ps_final)   # this candidate against the submitted edit, in % of the ORIGINAL CRPS
        row = {"candidate": name, "folder": folder, "forward_pass": k, "target_information": how,
               "max_rel_diff_to_tested_forecasts": diff,
               "practice_crps_change_pct": float(passes.loc[k, "crps_change_pct"]),
               "sealed_crps": metrics.summarize(ps1)["crps"], "sealed_mase": metrics.summarize(ps1)["mase"],
               "sealed_crps_change_pct": p["crps_rel_change_pct"],
               "sealed_crps_se_pct": 100 * p["crps_diff_se"] / p["crps_ref"],
               "sealed_mase_change_pct": p["mase_rel_change_pct"],
               "sealed_unseen_crps_change_pct": metrics.paired(sub(ps1, unseen), sub(ps0, unseen))["crps_rel_change_pct"],
               "sealed_trend_carried": trend_carried(df, q1),
               "vs_final_crps_diff_pct": 100 * vf["crps_diff"] / p["crps_ref"],
               "vs_final_crps_se_pct": 100 * vf["crps_diff_se"] / p["crps_ref"]}
        for lo, hi, tag in LENGTH_BINS:
            m = (length >= lo) & (length <= hi)
            pl = metrics.paired(sub(ps1, m), sub(ps0, m))
            row[f"sealed_crps_change_pct_len_{tag}"] = pl["crps_rel_change_pct"]
            row[f"sealed_crps_se_pct_len_{tag}"] = 100 * pl["crps_diff_se"] / pl["crps_ref"]
        rows.append(row)
        print(f"{name:6s} {folder}  same as tested: {diff:.1e}   practice {row['practice_crps_change_pct']:+.2f} %   "
              f"sealed CRPS {p['crps_rel_change_pct']:+.2f} % (se {row['sealed_crps_se_pct']:.2f})  "
              f"MASE {p['mase_rel_change_pct']:+.2f} %   unseen {row['sealed_unseen_crps_change_pct']:+.2f} %   "
              f"<=32: {row['sealed_crps_change_pct_len_le32']:+.2f}  33-48: {row['sealed_crps_change_pct_len_33to48']:+.2f}  "
              f"trend {row['sealed_trend_carried']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(DATA / "sonnet_candidates.csv", index=False)
    print("written", DATA / "sonnet_candidates.csv")


if __name__ == "__main__":
    main()
