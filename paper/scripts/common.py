"""Shared definitions for the paper scripts: which runs are compared, their labels and fixed colours."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # the NeuralTrimmer project
PAPER = ROOT / "paper"
DATA = PAPER / "data"
FIG = PAPER / "figures"
RAW = DATA / "raw_forecasts"

# key, label, edit directory (None = unedited model), colour (validated categorical slots; original in neutral grey)
METHODS = [
    ("original", "TimesFM 2.5 (original)", None, "#8a8984"),
    ("sonnet", "NeuralTrimmer: Claude Sonnet 5.5", ROOT / "runs/s55_max_p50/work/edited", "#2a78d6"),
    ("astra", "NeuralTrimmer: GPT-6 Astra", ROOT / "runs/astra_max_p50/work/edited", "#eb6834"),
    ("lora", "LoRA fine-tuning (r = 16)", ROOT / "runs/ft_lora_r16_lr1e-4/work/edited", "#1baf7a"),
    ("full", "Full fine-tuning", ROOT / "runs/ft_full_lr1e-5/work/edited", "#eda100"),
]
SHORT = {"original": "Original", "sonnet": "Sonnet 5.5 edit", "astra": "Astra edit", "lora": "LoRA",
         "full": "Full FT"}
COLOR = {k: c for k, _, _, c in METHODS}
RUNS = {"sonnet": ROOT / "runs/s55_max_p50", "astra": ROOT / "runs/astra_max_p50",
        "lora": ROOT / "runs/ft_lora_r16_lr1e-4", "full": ROOT / "runs/ft_full_lr1e-5"}
AGENTS = ["sonnet", "astra"]
PRACTICE_ORIGINS = [6, 7, 9, 12, 15]


def available():
    """Methods whose edit exists (the original always does)."""
    return [m for m in METHODS if m[2] is None or any(Path(m[2]).glob("*.npy"))]
