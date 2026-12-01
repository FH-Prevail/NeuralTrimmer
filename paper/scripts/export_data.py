"""Export every number the paper uses from the run folders into paper/data/*.csv (CPU, seconds).

Sources: runs/*/eval/sealed.json, runs/*/eval/collateral.json, data/leaderboard_*.json, the agents' logs
(state.json, tool_calls.jsonl, turns/*/run_*.json, driver.log) and the fine-tuning logs (train_log.json).
"""
from __future__ import annotations

import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import AGENTS, DATA, METHODS, ROOT, RUNS, SHORT  # noqa: E402

# What each of an agent's forward passes was, read from the agent's own notebook (/work/notes.md) and requests.
# Only passes listed here get a label; "candidate" = an edit the agent proposed as an improvement.
PASS_LABELS = {
    "sonnet": {
        3: ("candidate", "v0: first ff1 edit"), 5: ("candidate", "v1: neuron pair, min-norm write"),
        6: ("candidate", "v2: natural write direction"), 10: ("candidate", "v3a: feedback law (input features)"),
        11: ("candidate", "v3b-1: + hidden-state readout"), 13: ("candidate", "v3c: 6 pairs (failed)"),
        25: ("candidate", "v4a: distilled oracle"), 26: ("candidate", "v4b: label-informed ridge"),
        32: ("candidate", "v5: label ridge, strength 0.85"), 39: ("candidate", "v5: strength 0.7 (final)"),
        34: ("ablation", "final edit, input readout only"), 35: ("ablation", "final edit, hidden readout only"),
        36: ("dose", "strength 0.5"), 37: ("dose", "strength 1.2"), 38: ("dose", "sign reversed (-0.85)"),
        43: ("knockout", "zero 10 gate neurons (original weights)"),
        44: ("knockout", "zero 30 gate neurons (original weights)"),
        45: ("knockout", "zero 10 control neurons (original weights)"),
    },
    "astra": {
        5: ("candidate", "zero 4 layer-19 neurons"), 9: ("candidate", "4 layer-19 neurons x(-2)"),
        11: ("candidate", "30 neurons L17-19, strength 1"), 13: ("candidate", "strength 4"),
        16: ("candidate", "strength 8"), 31: ("candidate", "35 neurons, strength 8 (final)"),
        37: ("candidate", "narrower 23 neurons"), 7: ("dose", "4 layer-19 neurons x2"),
        18: ("ablation", "layer 17 only"), 20: ("ablation", "layer 18 only"), 22: ("ablation", "layer 19 only"),
        25: ("ablation", "noise neurons only, strength 1"), 27: ("ablation", "noise neurons only, strength 4"),
        29: ("ablation", "noise neurons only, strength 8"),
        40: ("control", "orthogonal direction, norm-matched"), 42: ("control", "reversed direction"),
        45: ("confirmation", "all series, origin 6; reserved subset scored offline"), 46: ("confirmation", "all series, origin 12; reserved subset scored offline"),
        47: ("confirmation", "all series, origin 18; reserved subset scored offline"), 48: ("confirmation", "all series, origin 24; reserved subset scored offline"),
        49: ("confirmation", "all series, origin 30; reserved subset scored offline"), 50: ("confirmation", "all series, origin 36; reserved subset scored offline"),
    },
}


def _load(p: Path):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def sealed_tables():
    orig = _load(ROOT / "data/eval_original.json")
    rows, cats = [], []
    rows.append({"method": "original", "label": SHORT["original"], "crps": orig["original"]["crps"],
                 "mase": orig["original"]["mase"], "n": orig["original"]["n"]})
    for key, label, _, _ in METHODS[1:]:
        s = _load(RUNS[key] / "eval/sealed.json")
        if not s:
            continue
        p, g = s["paired_edited_minus_original"], s["by_group"]
        rows.append({"method": key, "label": SHORT[key], "crps": s["edited"]["crps"], "mase": s["edited"]["mase"],
                     "n": s["edited"]["n"], "crps_change_pct": p["crps_rel_change_pct"],
                     "crps_se_pct": 100 * p["crps_diff_se"] / p["crps_ref"], "mase_change_pct": p["mase_rel_change_pct"],
                     "mase_se_pct": 100 * p["mase_diff_se"] / p["mase_ref"],
                     "series_better": p.get("series_better_crps"), "series_worse": p.get("series_worse_crps"),
                     "practice_series_crps_change_pct": g["practice"]["crps_rel_change_pct"],
                     "unseen_series_crps_change_pct": g["unseen"]["crps_rel_change_pct"],
                     "practice_series_mase_change_pct": g["practice"]["mase_rel_change_pct"],
                     "unseen_series_mase_change_pct": g["unseen"]["mase_rel_change_pct"],
                     "edited_tensors": len(s["edited_tensors"])})
        for c, v in s["by_category"].items():
            cats.append({"method": key, "category": c, "n": v["n"], "crps_change_pct": v["crps_rel_change_pct"],
                         "crps_se_pct": 100 * v["crps_diff_se"] / v["crps_ref"],
                         "mase_change_pct": v["mase_rel_change_pct"]})
    pd.DataFrame(rows).to_csv(DATA / "sealed_summary.csv", index=False)
    pd.DataFrame(cats).to_csv(DATA / "sealed_by_category.csv", index=False)

    lb = _load(ROOT / "data/leaderboard_m4_yearly.json")
    board = [{"model": m, "crps": v["crps"], "mase": v["mase"], "wape": v.get("wape"), "source": "GIFT-Eval leaderboard"}
             for m, v in lb["models"].items()]
    for r in rows[1:]:
        board.append({"model": f"TimesFM 2.5 + {r['label']}", "crps": r["crps"], "mase": r["mase"], "source": "this paper"})
    pd.DataFrame(board).sort_values("crps").to_csv(DATA / "leaderboard_m4_yearly.csv", index=False)


def collateral_table():
    rows = []
    for key, *_ in METHODS[1:]:
        c = _load(RUNS[key] / "eval/collateral.json")
        if not c:
            continue
        for ds, v in c.items():
            if "skipped" in v:
                continue
            p = v["paired"]
            rows.append({"method": key, "dataset": ds, "config": v["config"], "windows": v["windows"],
                         "prediction_length": v["prediction_length"], "crps_original": v["original"]["crps"],
                         "mase_original": v["original"]["mase"],
                         "leaderboard_crps": (v.get("leaderboard_timesfm25") or {}).get("crps"),
                         "leaderboard_mase": (v.get("leaderboard_timesfm25") or {}).get("mase"),
                         "crps_edited": v["edited"]["crps"], "mase_edited": v["edited"]["mase"],
                         "crps_change_pct": p["crps_rel_change_pct"],
                         "crps_se_pct": 100 * p["crps_diff_se"] / p["crps_ref"], "mase_change_pct": p["mase_rel_change_pct"]})
    pd.DataFrame(rows).to_csv(DATA / "collateral.csv", index=False)


def _items_desc(items):
    if items == "all" or items is None:
        return "all"
    if isinstance(items, dict):
        return ",".join(f"{k}={v}" for k, v in sorted(items.items()))
    return f"list of {len(items)} ids"


def agent_tables():
    traj, runs = [], []
    for key in AGENTS:
        d = RUNS[key]
        st = _load(d / "state.json")
        if not st:
            continue
        calls = [json.loads(line) for line in (d / "tool_calls.jsonl").read_text().splitlines() if line.strip()]
        # original CRPS of each window set (request without the model field), to pair edited-only passes
        orig_by_windows = {}
        labels = PASS_LABELS.get(key, {})
        for c in calls:
            if c["kind"] != "forward":
                continue
            req, res = c["request"], c["result"]
            row = {"agent": key, "pass": int(c["n"]), "turn": int(c["turn"]), "time": c["time"], "type": req.get("type"),
                   "model": req.get("model"), "windows": res.get("windows"), "items": _items_desc(req.get("items")),
                   "origins": str(req.get("origins")), "edited_tensors": len(res.get("edited_tensors") or []),
                   "label_kind": labels.get(int(c["n"]), ("", ""))[0], "label": labels.get(int(c["n"]), ("", ""))[1]}
            if res.get("type") == "forecast":
                wkey = (row["items"], row["origins"])
                m = res["models"]
                if "original" in m:
                    orig_by_windows[wkey] = m["original"]
                o = m.get("original") or orig_by_windows.get(wkey)
                e = m.get("edited")
                for tag, v in (("original", o), ("edited", e)):
                    if v:
                        row[f"crps_{tag}"] = v["crps"]
                        row[f"mase_{tag}"] = v["mase"]
                        row[f"slope_ratio_{tag}"] = v.get("forecast_slope_over_recent_slope_median")
                        row[f"coverage_{tag}"] = v.get("coverage_10_90")
                        row[f"share_median_below_actual_{tag}"] = v.get("share_median_below_actual")
                        row["actual_slope_ratio"] = v.get("actual_slope_over_recent_slope_median")
                if o and e:
                    row["crps_change_pct"] = 100 * (e["crps"] / o["crps"] - 1)
                    row["mase_change_pct"] = 100 * (e["mase"] / o["mase"] - 1)
            traj.append(row)

        # usage and timing
        out_tok, in_tok, reason_tok, seconds, tool_attempts = 0, 0, 0, 0.0, 0
        thread_last = None   # codex exec reports usage cumulated over a thread (= one conversation of the harness)
        for f in sorted(glob.glob(str(d / "turns/*/run_*.json"))):
            r = json.loads(Path(f).read_text())
            seconds += r.get("seconds") or 0
            if "response" in r:   # Claude Code (run on a subscription; its price field is not used)
                resp = r["response"] or {}
                u = resp.get("usage") or {}
                out_tok += u.get("output_tokens") or 0
                reason_tok += ((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
                in_tok += sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            else:                 # codex exec: count each thread once, at its last record (the counters restart
                u = r.get("usage") or {}   # when the harness opens a new conversation; output includes reasoning)
                if thread_last and (u.get("input_tokens") or 0) < (thread_last.get("input_tokens") or 0):
                    out_tok += thread_last.get("output_tokens") or 0
                    reason_tok += thread_last.get("reasoning_output_tokens") or 0
                    in_tok += thread_last.get("input_tokens") or 0
                thread_last = u or thread_last
                tool_attempts += r.get("tool_attempts") or 0
        if thread_last:
            out_tok += thread_last.get("output_tokens") or 0
            reason_tok += thread_last.get("reasoning_output_tokens") or 0
            in_tok += thread_last.get("input_tokens") or 0
        log = (d / "driver.log").read_text().splitlines()
        t_end = datetime.strptime(log[-1][1:20], "%Y-%m-%d %H:%M:%S")
        t_start = datetime.strptime(st["started"], "%Y-%m-%d %H:%M:%S")
        runs.append({"agent": key, "model": st["model"], "backend": st["backend"], "effort": st["effort"],
                     "turns": st["turn"], "python_runs": st["python_runs"], "forward_passes": st["passes"],
                     "refused_requests": st["failed_requests"], "conversations": st["handoffs"] + 1,
                     "kernel_restarts": st["kernel_restarts"], "format_retries": st["format_retries"],
                     "started": st["started"], "finished": t_end.strftime("%Y-%m-%d %H:%M:%S"),
                     "wall_hours": round((t_end - t_start).total_seconds() / 3600, 2),
                     "model_call_hours": round(seconds / 3600, 2), "input_tokens": in_tok, "output_tokens": out_tok,
                     "reasoning_tokens": reason_tok, "tool_attempts_blocked": tool_attempts,
                     "done": st["done"]})
    pd.DataFrame(traj).to_csv(DATA / "agent_forward_passes.csv", index=False)
    pd.DataFrame(runs).to_csv(DATA / "agent_runs.csv", index=False)


def finetune_tables():
    rows, curves = [], []
    for key in ("lora", "full"):
        t = _load(RUNS[key] / "train_log.json")
        if not t:
            continue
        rows.append({"method": key, "trainable_numbers": t["trainable"], **{f"arg_{k}": v for k, v in t["args"].items()},
                     "best_dev_crps": t["best_dev"]["crps"], "best_dev_mase": t["best_dev"]["mase"]})
        for r in t["log"]:
            curves.append({"method": key, **r})
    pd.DataFrame(rows).to_csv(DATA / "finetune_runs.csv", index=False)
    pd.DataFrame(curves).to_csv(DATA / "finetune_curves.csv", index=False)


def edit_stats():
    """How much of the network each method changed: entries, relative size, numerical rank of the change."""
    import torch

    from neuraltrimmer.model import load_base_state

    base = load_base_state()
    total_editable = sum(v.numel() for k, v in base.items() if k.startswith("stacked_xf."))
    rows = []
    for key, _, edit_dir, _ in METHODS[1:]:
        files = sorted(Path(edit_dir).glob("*.npy"))
        if not files:
            continue
        changed, sq_delta, sq_base, ranks, layers = 0, 0.0, 0.0, [], set()
        for f in files:
            w0 = base[f.stem].float()
            w1 = torch.from_numpy(np.load(f)).float()
            dlt = w1 - w0
            changed += int((dlt != 0).sum())
            sq_delta += float((dlt ** 2).sum())
            sq_base += float((w0 ** 2).sum())
            layers.add(int(f.stem.split(".")[1]))
            if dlt.dim() == 2:
                s = torch.linalg.svdvals(dlt.double())
                ranks.append(int((s > s[0] * 1e-4).sum()) if s[0] > 0 else 0)  # float32 rounding sits near 1e-6
        rows.append({"method": key, "tensors": len(files), "layers": len(layers), "changed_entries": changed,
                     "share_of_transformer_entries_pct": 100 * changed / total_editable,
                     "relative_frobenius_change_pct": 100 * (sq_delta / sq_base) ** 0.5,
                     "max_rank_of_change": max(ranks) if ranks else None})
    pd.DataFrame(rows).to_csv(DATA / "edit_stats.csv", index=False)


def misc():
    h = _load(ROOT / "data/headroom_practice_origin6.json")
    if h:
        (DATA / "headroom_practice_origin6.json").write_text(json.dumps(h, indent=1))
    s = _load(ROOT / "data/split_stats.json")
    if s:
        (DATA / "split_stats.json").write_text(json.dumps(s, indent=1))
    (DATA / "leaderboard_timesfm25_all.json").write_text((ROOT / "data/leaderboard_timesfm25_all.json").read_text())
    full = ROOT / "data/leaderboard_full_m4_yearly.csv"   # all 163 GIFT-Eval entries for m4_yearly (with type, leakage)
    if full.exists():
        (DATA / "leaderboard_full_m4_yearly.csv").write_text(full.read_text())


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    sealed_tables()
    collateral_table()
    agent_tables()
    finetune_tables()
    misc()
    if "--no-edit-stats" not in sys.argv:
        edit_stats()
    for f in sorted(DATA.glob("*.csv")):
        print(f"{f.name:32s} {len(pd.read_csv(f)):5d} rows")
