"""Gradient fine-tuning baseline: what ordinary training achieves with the same practice data and the same
editable scope (the 20 transformer layers). This is the yardstick for NeuralTrimmer's understanding-based edits.

`diff_forecast` re-implements TimesFM 2.5's forecast path (normalisation, patch RevIN, both heads, flip
invariance, continuous quantile head, non-negativity) differentiably; `check` verifies it reproduces the
library's forecasts. Training: AdamW on the quantile loss scaled by each window's seasonal error, practice
series split 85 / 15 into train and dev by item, early stopping on dev CRPS. The sealed test is scored with
`evaluate.py`, exactly like an agent's edit.

Usage: uv run python -m neuraltrimmer.finetune --out runs/ft_lora_r16 --mode lora --lr 1e-4 --epochs 3
       uv run python -m neuraltrimmer.finetune --out runs/ft_full --mode full --lr 1e-5 --gpu-fraction 0.95
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .data import HORIZON, load_practice
from .model import EDITABLE, Forecaster

QL = torch.tensor(metrics.QUANTILES, dtype=torch.float32)


def _revin(x, mu, sigma, reverse=False):
    if mu.dim() == x.dim() - 1:
        mu, sigma = mu[..., None], sigma[..., None]
    elif mu.dim() == x.dim() - 2:
        mu, sigma = mu[..., None, None], sigma[..., None, None]
    if reverse:
        return x * sigma + mu
    return (x - mu) / torch.where(sigma < 1e-6, torch.ones_like(sigma), sigma)


def _pad(contexts, p=32, device="cuda"):
    L = int(math.ceil(max(len(c) for c in contexts) / p) * p)
    x = np.zeros((len(contexts), L), dtype=np.float32)
    m = np.ones((len(contexts), L), dtype=bool)
    for i, c in enumerate(contexts):
        c = np.asarray(c, dtype=np.float32)[-L:]
        x[i, L - len(c):] = c
        m[i, L - len(c):] = False
    return torch.from_numpy(x).to(device), torch.from_numpy(m).to(device)


def _one_direction(module, inputs, masks, params=None):
    from timesfm.torch import util

    b = inputs.shape[0]
    p = module.p
    pin = inputs.reshape(b, -1, p)
    pm = masks.reshape(b, -1, p)
    n = torch.zeros(b, device=inputs.device)
    mu = torch.zeros(b, device=inputs.device)
    sg = torch.zeros(b, device=inputs.device)
    mus, sgs = [], []
    for i in range(pin.shape[1]):
        (n, mu, sg), _ = util.update_running_stats(n, mu, sg, pin[:, i], pm[:, i])
        mus.append(mu)
        sgs.append(sg)
    cmu, csg = torch.stack(mus, 1), torch.stack(sgs, 1)
    normed = torch.where(pm, torch.zeros_like(pin), _revin(pin, cmu, csg))
    if params is None:
        (_, _, out_ts, out_qs), _ = module(normed, pm, None)
    else:  # substitute weights (e.g. base + LoRA delta) without touching the module
        (_, _, out_ts, out_qs), _ = torch.func.functional_call(module, params, (normed, pm, None), strict=False)
    pf = _revin(out_ts, cmu, csg, reverse=True).reshape(b, -1, module.o, module.q)[:, -1]
    qs = _revin(out_qs, cmu, csg, reverse=True).reshape(b, -1, module.os, module.q)[:, -1]
    return pf, qs


def diff_forecast(module, contexts, horizon=HORIZON, device="cuda", params=None):
    """Quantiles (n, horizon, 9), differentiable; equals the library forecast."""
    x, m = _pad(contexts, module.p, device)
    pos = torch.all(x >= 0, dim=-1, keepdim=True)
    mu = x.mean(-1, keepdim=True)
    sg = x.std(-1, keepdim=True)
    xn = _revin(x, mu, sg)
    pf, qs = _one_direction(module, xn, m, params)
    fpf, fqs = _one_direction(module, -xn, m, params)
    flip = lambda t: torch.cat([t[..., :1], torch.flip(t[..., 1:], dims=(-1,))], dim=-1)
    pf = (pf - flip(fpf)) / 2
    qs = (qs - flip(fqs)) / 2
    med = pf[:, :horizon, 5:6]
    full = torch.cat([pf[:, :horizon, :1], qs[:, :horizon, 1:5] - qs[:, :horizon, 5:6] + med, med,
                      qs[:, :horizon, 6:10] - qs[:, :horizon, 5:6] + med], dim=-1)
    full = _revin(full, mu, sg, reverse=True)
    full = torch.where(pos[..., None], torch.clamp(full, min=0.0), full)
    return fix_crossing(full[..., 1:])


def fix_crossing(q):
    """The library's rule (it commutes with the de-normalisation and the clip at 0): working outwards from the
    median (index 4), a lower quantile is capped at the next higher one, a higher one raised to the next lower."""
    cols = list(q.unbind(-1))
    for i in (3, 2, 1, 0):
        cols[i] = torch.minimum(cols[i], cols[i + 1])
    for i in (5, 6, 7, 8):
        cols[i] = torch.maximum(cols[i], cols[i - 1])
    return torch.stack(cols, dim=-1)


def check(fc: Forecaster, n=2048):
    prac = load_practice()
    ctx = [h[:-HORIZON] for h in prac["history"][:n]]
    ref = fc.forecast(ctx, HORIZON)
    with torch.no_grad():
        q = torch.cat([diff_forecast(fc.module, ctx[s:s + 1024]) for s in range(0, n, 1024)]).cpu().numpy()
    err_med = np.abs(q[..., 4] - ref[..., 4]) / (np.abs(ref[..., 4]) + 1)
    err_all = np.abs(q - ref) / (np.abs(ref) + 1)
    return float(err_med.max()), float(err_all.max())


def windows(prac, ids, origins):
    sel = prac[prac["item_id"].isin(ids)]
    ctx, ys = [], []
    for o in origins:
        for h in sel["history"]:
            if len(h) - o >= 6:
                ctx.append(h[:len(h) - o])
                ys.append(h[len(h) - o:len(h) - o + HORIZON])
    return ctx, np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--origins", default="6,12,18,24")
    ap.add_argument("--dev-share", type=float, default=0.15)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--mode", choices=["lora", "full"], default="lora")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--gpu-fraction", type=float, default=0.55, help="cap, so a running agent's server keeps room")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(args.gpu_fraction)
    fc = Forecaster()
    med_err, all_err = check(fc)
    print(f"diff_forecast vs library: max rel. error median {med_err:.2e}, all quantiles {all_err:.2e}")
    if args.check_only:
        return
    assert med_err < 1e-4 and all_err < 1e-4, "differentiable forward does not match the library"

    prac = load_practice()
    rng = np.random.default_rng(7)
    ids = prac["item_id"].to_numpy()
    dev_ids = set(rng.choice(ids, size=int(args.dev_share * len(ids)), replace=False))
    tr_ids = [i for i in ids if i not in dev_ids]
    origins = [int(o) for o in args.origins.split(",")]
    tr_ctx, tr_y = windows(prac, tr_ids, origins)
    dv_ctx, dv_y = windows(prac, list(dev_ids), [6])
    tr_scale = np.array([max(metrics.seasonal_error(c), 1e-8) for c in tr_ctx])
    dv_scale = np.array([metrics.seasonal_error(c) for c in dv_ctx])
    print(f"train windows {len(tr_ctx)} (origins {origins}), dev windows {len(dv_ctx)}")

    mod = fc.module
    for p in mod.parameters():
        p.requires_grad_(False)
    base = {n: p for n, p in mod.named_parameters()}
    if args.mode == "full":
        train = [p for n, p in mod.named_parameters() if EDITABLE.match(n)]
        for p in train:
            p.requires_grad_(True)
        lora = {}
    else:  # LoRA on every matrix of the 20 transformer layers: W' = W + (alpha / r) * B @ A
        lora = {}
        for n, p in mod.named_parameters():
            if EDITABLE.match(n) and p.dim() == 2:
                A = (torch.randn(args.rank, p.shape[1], device="cuda") / math.sqrt(p.shape[1])).requires_grad_(True)
                B = torch.zeros(p.shape[0], args.rank, device="cuda", requires_grad=True)
                lora[n] = (A, B)
        train = [t for ab in lora.values() for t in ab]
    n_train = sum(t.numel() for t in train)
    print(f"mode {args.mode}: {n_train:,} trainable numbers ({len(lora)} LoRA matrices)" if lora else
          f"mode {args.mode}: {n_train:,} trainable numbers")
    opt = torch.optim.AdamW(train, lr=args.lr, weight_decay=0.0)
    lev = QL.to("cuda")[None, None, :]
    scale_lora = args.alpha / args.rank

    def merged():
        if not lora:
            return None
        return {n: base[n] + scale_lora * (B @ A) for n, (A, B) in lora.items()}

    def edited_state():
        if not lora:
            return {n: p.detach().cpu().clone() for n, p in mod.named_parameters() if EDITABLE.match(n)}
        with torch.no_grad():
            return {n: t.detach().cpu().clone() for n, t in merged().items()}

    def dev_score():
        with torch.no_grad():
            pr = merged()
            q = torch.cat([diff_forecast(mod, dv_ctx[s:s + 1024], params=pr) for s in range(0, len(dv_ctx), 1024)])
        ps = metrics.per_series(dv_y, q.cpu().numpy().astype(np.float64), dv_scale)
        return metrics.summarize(ps)

    args.out.mkdir(parents=True, exist_ok=True)
    best = dev_score()
    print("dev before training:", best, flush=True)
    best_state = None
    log = [{"step": 0, **best}]
    step = 0
    t0 = time.time()
    for ep in range(args.epochs):
        order = rng.permutation(len(tr_ctx))
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            q = diff_forecast(mod, [tr_ctx[i] for i in idx], params=merged())
            y = torch.tensor(tr_y[idx], dtype=torch.float32, device="cuda")[..., None]
            sc = torch.tensor(tr_scale[idx], dtype=torch.float32, device="cuda")[:, None, None]
            loss = (2 * torch.abs((y - q) * ((y <= q).float() - lev)) / sc).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train, 1.0)
            opt.step()
            step += 1
            if step % args.eval_every == 0:
                d = dev_score()
                log.append({"step": step, "epoch": ep, "train_loss": float(loss), **d})
                print(f"step {step} ep {ep} loss {float(loss):.4f} dev CRPS {d['crps']:.5f} MASE {d['mase']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                if d["crps"] < best["crps"]:
                    best = d
                    best_state = edited_state()
    d = dev_score()
    log.append({"step": step, "final": True, **d})
    if d["crps"] < best["crps"]:
        best = d
        best_state = edited_state()
    (args.out / "train_log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                                                          "trainable": n_train, "log": log, "best_dev": best}, indent=1))
    ed = args.out / "work" / "edited"
    ed.mkdir(parents=True, exist_ok=True)
    if best_state:
        for n, t in best_state.items():
            if not torch.equal(t, fc.base[n].float()):
                np.save(ed / f"{n}.npy", t.numpy().astype(np.float32))
    print("best dev:", best, "->", ed)


if __name__ == "__main__":
    main()
