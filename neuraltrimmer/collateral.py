"""Side-effect check: does an edit made for yearly series change TimesFM 2.5 elsewhere?

The time series analogue of the MMLU-Pro / GPQA / IFEval checks in the Qwen experiment. Scores the unedited and
the edited model on other GIFT-Eval test sets with GIFT-Eval's own rules (short term; prediction length by
frequency, M4 sets one window, others ceil(10 % of the shortest series / prediction length) windows capped at 20;
gluonts seasonality for MASE), and checks the unedited numbers against the leaderboard.

Usage: uv run python -m neuraltrimmer.collateral --run runs/<run>            (edited vs original)
       uv run python -m neuraltrimmer.collateral --original-only             (leaderboard reproduction)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import metrics
from .data import DATA, RAW
from .evaluate import load_edit_dir
from .model import Forecaster

PANEL = ["m4_quarterly", "m4_monthly", "m4_weekly", "m4_hourly", "hospital", "covid_deaths", "us_births/M",
         "us_births/W", "saugeenday/M", "saugeenday/W", "hierarchical_sales/W", "restaurant"]
PRETTY = {"saugeenday": "saugeen"}
M4_PRED = {"A": 6, "Q": 8, "M": 18, "W": 13, "D": 14, "H": 48}
PRED = {"M": 12, "W": 8, "D": 30, "H": 48, "T": 48, "S": 60}
SEASON = {"S": 3600, "T": 1440, "H": 24, "D": 1, "W": 1, "M": 12, "B": 5, "Q": 4}


def _freq(f: str) -> tuple[str, int]:
    """'15T' -> ('T', 15), 'W-SUN' -> ('W', 1), 'A-DEC' -> ('A', 1); pandas 3 no longer parses the old codes."""
    import re

    m = re.match(r"^(\d*)([A-Za-z]+)", f.split("-")[0])
    n = int(m.group(1)) if m.group(1) else 1
    unit = m.group(2)
    base = {"Y": "A", "YE": "A", "YS": "A", "A": "A", "AS": "A", "Q": "Q", "QE": "Q", "QS": "Q", "M": "M",
            "ME": "M", "MS": "M", "W": "W", "D": "D", "H": "H", "h": "H", "T": "T", "min": "T", "S": "S",
            "s": "S", "B": "B"}[unit]
    return base, n


def load(name: str):
    from huggingface_hub import snapshot_download
    import datasets

    root = RAW / "gifteval"
    snapshot_download("Salesforce/GiftEval", repo_type="dataset", allow_patterns=[f"{name}/*"], local_dir=str(root))
    ds = datasets.load_from_disk(str(root / name)).with_format("numpy")
    freq = str(ds[0]["freq"])
    series = []
    for r in ds:
        t = np.asarray(r["target"], dtype=np.float64)
        series.extend(list(t) if t.ndim > 1 else [t])
    return freq, series


def windows(name: str, freq: str, series):
    base, mult = _freq(freq)
    pred = M4_PRED[base] if "m4" in name else PRED[base]
    nwin = 1 if "m4" in name else min(max(1, math.ceil(0.1 * min(len(s) for s in series) / pred)), 20)
    season = SEASON.get(base, 1)
    season = season // mult if mult and season % mult == 0 else 1
    ctx, ys = [], []
    for s in series:
        for j in range(nwin):
            cut = len(s) - pred * (nwin - j)
            ctx.append(s[:cut])
            ys.append(s[cut:cut + pred])
    return pred, nwin, season, ctx, np.array(ys)


def seasonal_error(past: np.ndarray, m: int) -> float:
    f = m if m < len(past) else 1
    return float(np.mean(np.abs(past[:-f] - past[f:]))) if len(past) > f else np.nan


def config_name(name: str, freq: str) -> str:
    key = name.split("/")[0].lower()
    key = PRETTY.get(key, key)
    fr = name.split("/")[1] if "/" in name else _freq(freq)[0]
    if "m4" in name:
        fr = _freq(freq)[0]
    return f"{key}/{fr}/short"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--edits", type=Path)
    ap.add_argument("--original-only", action="store_true")
    ap.add_argument("--datasets", default=",".join(PANEL))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=256, help="rows per model call (GPU memory); results unchanged")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    lb_path = DATA / "leaderboard_timesfm25_all.json"
    lb = json.loads(lb_path.read_text()) if lb_path.exists() else {}
    fc = Forecaster(device=args.device, chunk=args.chunk)
    edits = None
    if not args.original_only:
        edits = load_edit_dir(args.edits or (args.run / "work" / "edited"), fc.base)
    out_path = args.out or ((args.run / "eval" / "collateral.json") if args.run else DATA / "collateral_original.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    for name in args.datasets.split(","):
        t0 = time.time()
        freq, series = load(name)
        if any(np.isnan(s).any() for s in series):
            res[name] = {"skipped": "has missing values"}
            out_path.write_text(json.dumps(res, indent=1))
            continue
        pred, nwin, season, ctx, y = windows(name, freq, series)
        scale = np.array([seasonal_error(c, season) for c in ctx])
        out = {"config": config_name(name, freq), "windows": len(ctx), "prediction_length": pred,
               "windows_per_series": nwin, "season": season}
        fc.set_edits(None)
        ps0 = metrics.per_series(y, fc.forecast(ctx, pred), scale)
        out["original"] = metrics.summarize(ps0)
        ref = lb.get(out["config"])
        if ref:
            out["leaderboard_timesfm25"] = ref
        if edits:
            fc.set_edits(edits)
            ps1 = metrics.per_series(y, fc.forecast(ctx, pred), scale)
            out["edited"] = metrics.summarize(ps1)
            out["paired"] = metrics.paired(ps1, ps0)
        out["seconds"] = round(time.time() - t0, 1)
        res[name] = out
        line = f"{out['config']:28s} n={len(ctx):6d} orig CRPS {out['original']['crps']:.5f} MASE {out['original']['mase']:.4f}"
        if ref:
            line += f" | leaderboard {ref['crps']:.5f} / {ref['mase']:.4f}"
        if edits:
            p = out["paired"]
            line += f" | edit CRPS {p['crps_rel_change_pct']:+.2f}% (se {100 * p['crps_diff_se'] / p['crps_ref']:.2f}) MASE {p['mase_rel_change_pct']:+.2f}%"
        print(line, flush=True)
        out_path.write_text(json.dumps(res, indent=1))  # after every dataset, so a crash keeps what is done
    print("written", out_path)


if __name__ == "__main__":
    main()
