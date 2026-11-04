"""TimesFM 2.5 (200M, PyTorch) with weight edits applied, forecasting with the exact GIFT-Eval protocol.

The GIFT-Eval leaderboard entry for TimesFM-2.5 (notebooks/timesfm2p5.ipynb in the gift-eval repo) runs batches of
1,024 series in dataset order, compiles each batch with max_context = min(15360, the longest series in the batch
rounded up to a multiple of 32), and uses: infer_is_positive, use_continuous_quantile_head, fix_quantile_crossing,
force_flip_invariance, normalize_inputs.  The input normalisation is computed over the left-padded batch, so batch
composition matters slightly; `forecast` reproduces the leaderboard batching when given the series in dataset order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .rules import EDITABLE, check_edit  # noqa: F401  (re-exported)

REPO_ID = "google/timesfm-2.5-200m-pytorch"
BATCH = 1024
def checkpoint_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO_ID, "model.safetensors"))


def load_base_state() -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    return load_file(str(checkpoint_path()))


@dataclass
class Forecaster:
    device: str = "cuda"
    max_horizon: int = 128  # first output patch; identical first-6-step forecasts to GIFT-Eval's 1024
    chunk: int = BATCH  # rows per model call inside a GIFT batch; each row is computed independently, so a smaller
    # chunk (same max_context) only saves GPU memory on long series
    _tfm: object = field(default=None, init=False, repr=False)
    base: dict = field(default=None, init=False, repr=False)
    current_edits: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        from timesfm.timesfm_2p5 import timesfm_2p5_torch

        self._tfm = timesfm_2p5_torch.TimesFM_2p5_200M_torch()
        self.base = load_base_state()
        self._tfm.model.load_state_dict(self.base, strict=True)
        self._tfm.model.to(self.device).eval()
        self._tfm.model.device = torch.device(self.device)
        self._tfm.model.device_count = 1

    @property
    def module(self):
        return self._tfm.model

    def set_edits(self, edits: dict[str, np.ndarray] | None) -> None:
        """Reset to the base weights, then apply `edits` (tensor name -> full replacement tensor)."""
        edits = edits or {}
        for name in set(self.current_edits) | set(edits):
            src = edits.get(name)
            t = self.base[name] if src is None else torch.as_tensor(np.asarray(src), dtype=torch.float32)
            self.module.state_dict()[name].copy_(t.to(self.device))
        self.current_edits = dict(edits)

    def _compile(self, max_len: int) -> None:
        from timesfm import configs

        p = self.module.p
        ctx = min(15360, int(math.ceil(max_len / p) * p))
        self._tfm.compile(
            forecast_config=configs.ForecastConfig(
                max_context=ctx, max_horizon=self.max_horizon, infer_is_positive=True,
                use_continuous_quantile_head=True, fix_quantile_crossing=True, force_flip_invariance=True,
                return_backcast=False, normalize_inputs=True, per_core_batch_size=min(self.chunk, BATCH),
            )
        )

    @torch.no_grad()
    def forecast(self, contexts: list[np.ndarray], horizon: int) -> np.ndarray:
        """Quantile forecasts (n, horizon, 9) for q = 0.1..0.9, in GIFT-Eval batches of 1,024 in the given order."""
        out = []
        for s in range(0, len(contexts), BATCH):
            batch = [np.asarray(c, dtype=np.float64) for c in contexts[s:s + BATCH]]
            self._compile(max(len(c) for c in batch))
            _, full = self._tfm.forecast(horizon=horizon, inputs=batch)
            out.append(np.asarray(full[:, :horizon, 1:], dtype=np.float64))
        return np.concatenate(out) if out else np.zeros((0, horizon, 9))
