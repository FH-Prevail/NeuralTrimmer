"""Data for NeuralTrimmer: GIFT-Eval M4 Yearly, split so the editor agent never sees any test value.

Layers of the split (all fixed by SEED):
  * SEALED TEST  - the last 6 values of every series (= the official M4 / GIFT-Eval m4_yearly test window).
                   Only `evaluate.py` reads them. The forward-pass server never loads this file.
  * UNSEEN       - 20 % of series, held out completely: the agent sees no value of them at all.
                   Their sealed test windows measure whether an edit transfers to new series of the domain.
  * PRACTICE     - the other 80 % of series, with the sealed 6 values cut off. This is all the agent
                   (and the forward-pass server) can ever touch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PRACTICE_DIR = DATA / "practice"      # agent-visible (mounted read-only into the sandbox)
SEALED_DIR = DATA / "sealed"          # never mounted, never read by the forward server

DATASET = "m4_yearly"
HORIZON = 6                            # GIFT-Eval M4_PRED_LENGTH_MAP["A"]
SEED = 20261104
UNSEEN_SHARE = 0.20


def download() -> Path:
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        "Salesforce/GiftEval", repo_type="dataset", allow_patterns=[f"{DATASET}/*"],
        local_dir=str(RAW / "gifteval"),
    )
    return Path(path) / DATASET


def load_raw() -> pd.DataFrame:
    import datasets

    ds = datasets.load_from_disk(str(RAW / "gifteval" / DATASET)).with_format("numpy")
    rows = [
        {"item_id": str(r["item_id"]), "freq": str(r["freq"]), "target": np.asarray(r["target"], dtype=np.float64)}
        for r in ds
    ]
    return pd.DataFrame(rows)


def m4_categories() -> dict[str, str]:
    """M4-info.csv gives each series its domain (Macro, Micro, Industry, Finance, Demographic, Other)."""
    path = RAW / "M4-info.csv"
    if not path.exists():
        import urllib.request

        url = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/M4-info.csv"
        urllib.request.urlretrieve(url, path)
    info = pd.read_csv(path)
    return dict(zip(info["M4id"].astype(str), info["category"].astype(str)))


def build() -> None:
    download()
    df = load_raw()
    cats = m4_categories()
    df["category"] = [cats.get(i, cats.get(f"Y{i}", "unknown")) for i in df["item_id"]]
    n = len(df)
    rng = np.random.default_rng(SEED)
    unseen = np.zeros(n, dtype=bool)
    unseen[rng.choice(n, size=int(round(UNSEEN_SHARE * n)), replace=False)] = True
    df["group"] = np.where(unseen, "unseen", "practice")

    lengths = df["target"].map(len)
    assert (lengths > HORIZON).all()
    df["history"] = df["target"].map(lambda t: t[:-HORIZON])
    df["test"] = df["target"].map(lambda t: t[-HORIZON:])

    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    PRACTICE_DIR.mkdir(parents=True, exist_ok=True)

    sealed = df[["item_id", "group", "category", "history", "test"]].copy()
    sealed["history"] = sealed["history"].map(list)
    sealed["test"] = sealed["test"].map(list)
    sealed.to_parquet(SEALED_DIR / "m4_yearly_sealed.parquet", index=False)

    prac = df[~unseen][["item_id", "category", "history"]].copy()
    prac["length"] = prac["history"].map(len)
    prac["history"] = prac["history"].map(list)
    prac.to_parquet(PRACTICE_DIR / "series.parquet", index=False)

    stats = {
        "dataset": "GIFT-Eval m4_yearly (M4 competition, yearly series)",
        "horizon": HORIZON,
        "series_total": int(n),
        "series_practice": int((~unseen).sum()),
        "series_unseen_never_shown": int(unseen.sum()),
        "practice_length_min_median_max": [int(prac["length"].min()), int(prac["length"].median()), int(prac["length"].max())],
        "practice_categories": prac["category"].value_counts().to_dict(),
        "seed": SEED,
    }
    (PRACTICE_DIR / "stats.json").write_text(json.dumps(stats, indent=1))
    (DATA / "split_stats.json").write_text(json.dumps(stats | {
        "unseen_categories": df[unseen]["category"].value_counts().to_dict()}, indent=1))
    print(json.dumps(stats, indent=1))


def load_practice() -> pd.DataFrame:
    df = pd.read_parquet(PRACTICE_DIR / "series.parquet")
    df["history"] = df["history"].map(lambda x: np.asarray(x, dtype=np.float64))
    return df


def load_sealed() -> pd.DataFrame:
    df = pd.read_parquet(SEALED_DIR / "m4_yearly_sealed.parquet")
    for c in ("history", "test"):
        df[c] = df[c].map(lambda x: np.asarray(x, dtype=np.float64))
    return df


if __name__ == "__main__":
    build()
