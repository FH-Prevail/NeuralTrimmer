"""Persistent Python kernel for the editor agent. Runs INSIDE the bubblewrap sandbox (no network, no GPU).

Protocol: one JSON line {"code": "..."} on stdin -> one JSON line {"output": "...", "ok": bool} on the protocol fd.
All prints, including C-level output, are captured through a file that fds 1 and 2 point to.
Mounted paths: /model (weights + source, read-only), /practice (read-only), /work (read-write), /harness (this file
and rules.py, read-only).
"""
import ast
import json
import os
import sys
import traceback

PROTO = os.fdopen(os.dup(1), "w", buffering=1)
CAPTURE = "/tmp/kernel_output.txt"
_cap_fd = os.open(CAPTURE, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
os.dup2(_cap_fd, 1)
os.dup2(_cap_fd, 2)
sys.stdout = os.fdopen(1, "w", buffering=1)
sys.stderr = os.fdopen(2, "w", buffering=1)

PRELUDE = r'''
import os, json, math
import numpy as np
import pandas as pd
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(8)
from safetensors import safe_open
import sys as _sys
_sys.path.insert(0, "/harness")
from rules import check_edit as _check_edit

_WEIGHTS = safe_open("/model/model.safetensors", "pt")
NAMES = sorted(_WEIGHTS.keys())
_EDIT_DIR = "/work/edited"
os.makedirs(_EDIT_DIR, exist_ok=True)

def load_original(name):
    """The unedited tensor as float32."""
    return _WEIGHTS.get_tensor(name).float().clone()

def load(name):
    """Your current edit of a tensor if there is one, else the original (float32)."""
    p = os.path.join(_EDIT_DIR, name + ".npy")
    return torch.from_numpy(np.load(p)).float() if os.path.exists(p) else load_original(name)

def save_edit(name, tensor):
    """Make `tensor` (full tensor, same shape) the current edit of `name`. Refused if out of scope."""
    t = torch.as_tensor(tensor).detach().float().cpu()
    orig = load_original(name) if name in NAMES else None
    reason = _check_edit(name, t, original=orig)
    if reason:
        raise ValueError("save_edit refused: " + reason)
    np.save(os.path.join(_EDIT_DIR, name + ".npy"), t.numpy().astype(np.float32))
    rel = float((t - orig).norm() / (orig.norm() + 1e-12))
    changed = int((t != orig).sum())
    print(f"saved edit {name}: {changed} of {t.numel()} entries changed, relative change {rel:.4g}")

def drop_edit(name):
    """Remove the edit of `name` (it returns to the original)."""
    p = os.path.join(_EDIT_DIR, name + ".npy")
    if os.path.exists(p):
        os.remove(p)

def edited():
    """Names of the currently edited tensors."""
    return sorted(f[:-4] for f in os.listdir(_EDIT_DIR) if f.endswith(".npy"))

PRACTICE = pd.read_parquet("/practice/series.parquet")
PRACTICE["history"] = PRACTICE["history"].map(lambda x: np.asarray(x, dtype=np.float64))
del _sys
'''

G = {"__name__": "__main__"}


def run(code: str) -> tuple[str, bool]:
    os.ftruncate(1, 0)
    os.lseek(1, 0, 0)
    ok = True
    try:
        tree = ast.parse(code, "<cell>", "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, "<cell>", "exec"), G)
        if last is not None:
            v = eval(compile(last, "<cell>", "eval"), G)
            if v is not None:
                print(repr(v))
    except SystemExit:
        print("SystemExit is ignored in this kernel.")
    except BaseException:
        ok = False
        et, ev, tb = sys.exc_info()
        # drop the kernel's own frames
        while tb is not None and tb.tb_frame.f_code.co_filename != "<cell>":
            tb = tb.tb_next
        traceback.print_exception(et, ev, tb)
    sys.stdout.flush()
    sys.stderr.flush()
    with open(CAPTURE, "rb") as f:
        out = f.read().decode("utf-8", "replace")
    return out, ok


out, ok = run(PRELUDE)
PROTO.write(json.dumps({"output": out, "ok": ok, "ready": True}) + "\n")
for line in sys.stdin:
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    out, ok = run(msg.get("code", ""))
    PROTO.write(json.dumps({"output": out, "ok": ok}) + "\n")
