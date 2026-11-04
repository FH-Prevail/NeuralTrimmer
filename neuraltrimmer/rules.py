"""Edit rules, shared by the sandbox's save_edit and the GPU server (which re-checks every edit it loads).

Kept free of any data or path code so it can be mounted into the sandbox on its own.
"""
from __future__ import annotations

import re

import numpy as np
import torch

# Only the 20 transformer layers may be edited (as in the Qwen experiment: no input embedding, no output layer).
# TimesFM's tokenizer is its input embedding; the two output projections map the last embedding to the forecast
# numbers, so editing them is a global output knob rather than a repair inside the network.
EDITABLE = re.compile(r"^stacked_xf\.\d+\.")


def check_edit(name: str, tensor, base: dict | None = None, original=None) -> str | None:
    """Return the reason an edit is refused, or None if it is in scope."""
    if base is not None:
        if name not in base:
            return f"unknown tensor {name!r}"
        original = base[name]
    if original is None:
        return f"unknown tensor {name!r}"
    if not EDITABLE.match(name):
        return f"{name} is outside the editable scope (only stacked_xf.<layer>.* tensors may change)"
    t = torch.as_tensor(np.asarray(tensor), dtype=torch.float32)
    b = torch.as_tensor(original).float()
    if tuple(t.shape) != tuple(b.shape):
        return f"shape {tuple(t.shape)} != original {tuple(b.shape)} for {name}"
    if not torch.isfinite(t).all():
        return f"non-finite values in {name}"
    nz = b.abs() > 1e-12
    if nz.sum() > 0 and not torch.equal(t, b):
        ratio = t[nz] / b[nz]
        if torch.allclose(ratio, ratio.mean().expand_as(ratio), rtol=1e-4, atol=1e-6) and torch.allclose(
            t[~nz], torch.zeros_like(t[~nz]), atol=1e-12
        ):
            return f"{name}: an edit that only multiplies the whole tensor by a constant is not allowed"
    return None
