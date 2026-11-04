"""Write animation/src/data.json from the paper's data, so the video shows the same numbers as the paper.

Usage (from the project root): uv run python animation/scripts/export_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from neuraltrimmer import metrics  # noqa: E402
from neuraltrimmer.data import load_sealed  # noqa: E402

DATA = ROOT / "paper/data"
RAW = DATA / "raw_forecasts"
OUT = ROOT / "animation/src/data.json"
KEYS = ["original", "sonnet", "astra", "lora", "full"]


def main():
    sealed = pd.read_csv(DATA / "sealed_summary.csv").set_index("method")
    raw = pd.read_csv(DATA / "raw_metrics_by_origin.csv")
    col = pd.read_csv(DATA / "collateral.csv")
    beh = pd.read_csv(DATA / "behaviour_sealed.csv").set_index("method")
    runs = pd.read_csv(DATA / "agent_runs.csv").set_index("agent")
    edits = pd.read_csv(DATA / "edit_stats.csv").set_index("method")
    lb = pd.read_csv(DATA / "leaderboard_m4_yearly.csv")

    out = {"methods": {}, "leaderboard": {}, "agents": {}}
    for k in KEYS:
        r = raw[(raw.method == k) & (raw.windows == "sealed")].iloc[0]
        m = {"crps": round(float(r.crps), 4), "mase": round(float(r.mase), 3), "wape": round(float(r.wape), 4),
             "trend": round(float(beh.loc[k, "trend_carried"]), 2)}
        if k != "original":
            m["dcrps"] = round(float(sealed.loc[k, "crps_change_pct"]), 1)
            m["unseen"] = round(float(sealed.loc[k, "unseen_series_crps_change_pct"]), 1)
            c = col[col.method == k]
            m["sideWorse"] = int(((c.crps_change_pct - 2 * c.crps_se_pct) > 0).sum())
            m["sideBetter"] = int(((c.crps_change_pct + 2 * c.crps_se_pct) < 0).sum())
            m["side"] = {d: round(float(v), 1) for d, v in zip(c.dataset, c.crps_change_pct)}
            # +1 worse, -1 better by more than two standard errors, 0 otherwise
            m["sideFlag"] = {d: int(v - 2 * se > 0) - int(v + 2 * se < 0)
                             for d, v, se in zip(c.dataset, c.crps_change_pct, c.crps_se_pct)}
            m["changed"] = int(edits.loc[k, "changed_entries"])
            m["rank"] = int(edits.loc[k, "max_rank_of_change"])
            m["layers"] = int(edits.loc[k, "layers"])
        out["methods"][k] = m
    out["actualTrend"] = round(float(beh["actual_trend_carried"].iloc[0]), 2)
    for model, name in (("Auto_ETS", "AutoETS"), ("Chronos-2", "Chronos-2"), ("TimesFM-3", "TimesFM 3")):
        out["leaderboard"][name] = round(float(lb[lb.model == model].crps.iloc[0]), 4)
    for a in ("sonnet", "astra"):
        out["agents"][a] = {"hours": round(float(runs.loc[a, "wall_hours"]), 1), "turns": int(runs.loc[a, "turns"]),
                            "passes": int(runs.loc[a, "forward_passes"]), "python": int(runs.loc[a, "python_runs"])}
    out["split"] = {"series": 22974, "unseen": 4595, "practice": 18379, "horizon": 6}
    # from the Sparks blog post (Takehi, Teoh, Zhang, Khattab, 2 Nov 2026), checked on the page on 2026-11-04
    out["sparks"] = {"before": 7.9, "after": 48.1, "weights": 131072, "model": "Qwen3.5-0.8B"}

    # one real sealed-test series with a clear trend, where the original flattens and the real values keep rising
    w = dict(np.load(RAW / "windows.npz", allow_pickle=False))
    fc = {k: dict(np.load(RAW / f"{k}.npz")) for k in KEYS}
    hist = load_sealed().set_index("item_id")["history"]
    ids, L, y = w["sealed_ids"], w["sealed_ctxlen"], w["sealed_y"]
    ps = {k: metrics.per_series(y, fc[k]["sealed"].astype(np.float64), w["sealed_scale"]) for k in KEYS}
    best, best_score = None, -1
    for i in np.flatnonzero((L >= 20) & (L <= 40)):
        h = np.asarray(hist[ids[i]], dtype=np.float64)[-10:]
        if np.std(h) == 0:
            continue
        r2 = np.corrcoef(np.arange(10), h)[0, 1] ** 2
        slope = (h[-1] - h[-6]) / 5
        if r2 < 0.95 or slope <= 0:
            continue
        actual_ratio = ((y[i] - h[-1]) / np.arange(1, 7)).mean() / slope
        if not 0.8 <= actual_ratio <= 1.2:
            continue
        e = {k: ps[k]["ql_sum"][i] for k in KEYS}
        if not (e["sonnet"] < e["original"] and e["astra"] < e["original"] and e["lora"] < e["original"]):
            continue
        score = e["original"] / max(e["lora"], 1e-9)
        if 2 < score < 6 and score > best_score:
            best, best_score = i, score
    i = best
    h = np.asarray(hist[ids[i]], dtype=np.float64)[-16:]
    out["example"] = {"id": str(ids[i]), "length": int(L[i]), "history": [round(v, 1) for v in h],
                      "actual": [round(float(v), 1) for v in y[i]],
                      "forecast": {k: [round(float(v), 1) for v in fc[k]["sealed"][i, :, 4]] for k in KEYS}}
    OUT.write_text(json.dumps(out, indent=1))
    print("written", OUT, "example series", ids[i])


if __name__ == "__main__":
    main()
