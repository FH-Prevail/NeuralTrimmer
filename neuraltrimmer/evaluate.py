"""Sealed evaluation of a submitted edit (never shown to the agent).

GIFT-Eval protocol on m4_yearly: every one of the 23,000 series, its full history as context, the official 6-year
test window, batches of 1,024 in dataset order, TimesFM 2.5's fixed forecast settings. Reports the leaderboard
metrics (CRPS = mean weighted quantile loss, MASE) for the unedited and the edited model, the paired difference with
its standard error, and the same split into PRACTICE series (whose earlier history the agent saw) and UNSEEN series
(never shown in any form).

Usage: uv run python -m neuraltrimmer.evaluate --run runs/<run>      (reads runs/<run>/work/edited/*.npy)
       uv run python -m neuraltrimmer.evaluate --original-only     (reproduce the leaderboard number)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import metrics
from .data import DATA, HORIZON, load_sealed
from .model import Forecaster, check_edit


def load_edit_dir(d: Path, base) -> dict[str, np.ndarray]:
    edits = {}
    for f in sorted(Path(d).glob("*.npy")):
        arr = np.load(f)
        reason = check_edit(f.stem, arr, base)
        if reason:
            raise SystemExit(f"submitted edit refused: {reason}")
        edits[f.stem] = arr
    return edits


def score(fc: Forecaster, df, edits) -> tuple[np.ndarray, dict]:
    fc.set_edits(edits)
    q = fc.forecast(list(df["history"]), HORIZON)
    scale = np.array([metrics.seasonal_error(h) for h in df["history"]])
    ps = metrics.per_series(np.stack(df["test"].to_numpy()), q, scale)
    return q, ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--edits", type=Path, help="directory of edited tensors (default: <run>/work/edited)")
    ap.add_argument("--original-only", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    t0 = time.time()
    df = load_sealed()
    fc = Forecaster()
    lb = json.loads((DATA / "leaderboard_m4_yearly.json").read_text())["models"]
    q0, ps0 = score(fc, df, None)
    res = {"dataset": "GIFT-Eval m4_yearly/A/short (sealed test)", "series": len(df),
           "original": metrics.summarize(ps0),
           "leaderboard": lb}
    if not args.original_only:
        edit_dir = args.edits or (args.run / "work" / "edited")
        edits = load_edit_dir(edit_dir, fc.base)
        if not edits:
            raise SystemExit(f"no edited tensors in {edit_dir}")
        q1, ps1 = score(fc, df, edits)
        res["edited_tensors"] = sorted(edits)
        res["edited"] = metrics.summarize(ps1)
        res["paired_edited_minus_original"] = metrics.paired(ps1, ps0)
        groups = {}
        for g in ("practice", "unseen"):
            m = (df["group"] == g).to_numpy()
            sub = lambda ps: {k: v[m] for k, v in ps.items()}
            groups[g] = metrics.paired(sub(ps1), sub(ps0))
        res["by_group"] = groups
        cats = {}
        for c in sorted(df["category"].unique()):
            m = (df["category"] == c).to_numpy()
            sub = lambda ps: {k: v[m] for k, v in ps.items()}
            cats[c] = metrics.paired(sub(ps1), sub(ps0))
        res["by_category"] = cats
    res["seconds"] = round(time.time() - t0, 1)
    out = args.out or ((args.run / "eval" / "sealed.json") if args.run else DATA / "eval_original.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    o = res["original"]
    print(f"original : CRPS {o['crps']:.5f}  MASE {o['mase']:.4f}   (leaderboard TimesFM-2.5: CRPS "
          f"{lb['TimesFM-2.5']['crps']:.5f}  MASE {lb['TimesFM-2.5']['mase']:.4f})")
    if "edited" in res:
        e, p = res["edited"], res["paired_edited_minus_original"]
        print(f"edited   : CRPS {e['crps']:.5f}  MASE {e['mase']:.4f}")
        print(f"change   : CRPS {p['crps_rel_change_pct']:+.2f}% (diff {p['crps_diff']:+.5f} +- {p['crps_diff_se']:.5f})   "
              f"MASE {p['mase_rel_change_pct']:+.2f}% (diff {p['mase_diff']:+.4f} +- {p['mase_diff_se']:.4f})")
        for g, v in res["by_group"].items():
            print(f"  {g:8s} n={v['n']:5d}  CRPS {v['crps_rel_change_pct']:+.2f}%  MASE {v['mase_rel_change_pct']:+.2f}%")
    print(f"written {out}")


if __name__ == "__main__":
    main()
