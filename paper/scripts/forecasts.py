"""Recompute every method's forecasts (GPU, run once after all runs finished).

Sealed test: all 22,974 M4 Yearly series, full history, the official 6-year window (GIFT-Eval protocol, the same
code path as neuraltrimmer.evaluate). Practice windows: every practice series cut at origins 6, 7, 9, 12, 15
(the same windows the agents' forward tool builds). Saves quantiles as float32 in paper/data/raw_forecasts/.

Usage: uv run python paper/scripts/forecasts.py [--device cuda] [--limit N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import PRACTICE_ORIGINS, RAW, available  # noqa: E402

from neuraltrimmer.data import HORIZON, load_practice, load_sealed  # noqa: E402
from neuraltrimmer.evaluate import load_edit_dir  # noqa: E402
from neuraltrimmer.model import Forecaster  # noqa: E402

MIN_CONTEXT = 6  # as in the forward tool


def practice_windows(prac, origin):
    ids, ctx, ys = [], [], []
    for item, h in zip(prac["item_id"], prac["history"]):
        cut = len(h) - origin
        if cut < MIN_CONTEXT:
            continue
        ids.append(item)
        ctx.append(h[:cut])
        ys.append(h[cut:cut + HORIZON])
    return ids, ctx, np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="first N series only (smoke test)")
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    sealed = load_sealed()
    prac = load_practice()
    if args.limit:
        sealed, prac = sealed.iloc[:args.limit], prac.iloc[:args.limit]
    windows = {"sealed": (list(sealed["item_id"]), list(sealed["history"]), np.stack(sealed["test"].to_numpy()))}
    for o in PRACTICE_ORIGINS:
        windows[f"origin{o}"] = practice_windows(prac, o)
    meta = {"sealed_group": sealed["group"].to_numpy().astype(str),
            "sealed_category": sealed["category"].to_numpy().astype(str)}
    for k, (ids, ctx, y) in windows.items():
        meta[f"{k}_ids"] = np.array(ids).astype(str)
        meta[f"{k}_y"] = y.astype(np.float64)
        meta[f"{k}_ctxlen"] = np.array([len(c) for c in ctx])
        meta[f"{k}_last"] = np.array([c[-1] for c in ctx], dtype=np.float64)
        # MASE scale (mean absolute one-step change) and the slope of the last 6 values (as in the forward tool)
        meta[f"{k}_scale"] = np.array([np.mean(np.abs(np.diff(c))) if len(c) > 1 else np.nan for c in ctx])
        meta[f"{k}_recent_slope"] = np.array([(c[-1] - c[-min(len(c), 6)]) / max(1, min(len(c), 6) - 1) for c in ctx])
    np.savez_compressed(RAW / "windows.npz", **meta)

    fc = Forecaster(device=args.device, chunk=args.chunk)
    for key, label, edit_dir, _ in available():
        t0 = time.time()
        fc.set_edits(load_edit_dir(edit_dir, fc.base) if edit_dir else None)
        out = {k: fc.forecast(v[1], HORIZON).astype(np.float32) for k, v in windows.items()}
        np.savez_compressed(RAW / f"{key}.npz", **out)
        print(f"{key:9s} {label:36s} {time.time() - t0:6.1f}s", flush=True)


if __name__ == "__main__":
    main()
