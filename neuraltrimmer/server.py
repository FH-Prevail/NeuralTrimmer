"""The forward-pass tool: the only way the editor agent can run TimesFM.

It runs on the GPU outside the sandbox, sees only the practice series (never the sealed test values), reads the
agent's current edit from <work>/edited/*.npy, and writes its results into <work>/fwd_<k>/.

Request types (JSON in a ```forward block):
  forecast   - forecasts practice windows with "original", "edited" or "both" weights and scores them
               (CRPS = weighted quantile loss, MASE); "both" gives an exact paired comparison.
  internals  - one model's forward pass on practice windows (or the agent's own series) that saves
               activations: residual stream after the tokenizer and after each layer, MLP hidden activations,
               attention outputs and probabilities, output-head hidden activations.
  probe      - forecasts for the agent's own series (e.g. a clean linear trend), no scoring unless
               targets are given.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .data import HORIZON, load_practice
from .model import BATCH, Forecaster, check_edit

MAX_WINDOWS = 20_000          # per model in a forecast pass
MAX_INTERNAL_WINDOWS = 4_096  # internals pass, last-token activations
MAX_INTERNAL_ALLPOS = 512     # internals pass with every patch position kept
MAX_ATTN_PROBS = 256
MAX_PROBE_SERIES = 20_000
MAX_PROBE_LEN = 2_048
MIN_CONTEXT = 6
FLIP = ("x", "minus_x")  # TimesFM 2.5 runs every forecast on x and on -x and averages (force_flip_invariance)


class RequestError(ValueError):
    """A request the server refuses; it does not count against the budget."""


def _bucket(n: int) -> str:
    return "<=20" if n <= 20 else "21-40" if n <= 40 else "41-80" if n <= 80 else ">80"


class ForwardServer:
    def __init__(self, work: Path, device: str = "cuda"):
        self.work = Path(work)
        self.fc = Forecaster(device=device)
        self.practice = load_practice()
        self.by_id = {iid: i for i, iid in enumerate(self.practice["item_id"])}

    # ------------------------------------------------------------------ edits
    def load_edits(self) -> dict[str, np.ndarray]:
        edits = {}
        d = self.work / "edited"
        if d.exists():
            for f in sorted(d.glob("*.npy")):
                name = f.stem
                arr = np.load(f)
                reason = check_edit(name, arr, self.fc.base)
                if reason:
                    raise RequestError(f"current edit refused: {reason}")
                edits[name] = arr
        return edits

    def _use(self, which: str, edits: dict) -> None:
        self.fc.set_edits(edits if which == "edited" else None)

    # ---------------------------------------------------------------- windows
    def _windows(self, req: dict) -> dict:
        items = req.get("items", "all")
        if items == "all":
            idx = np.arange(len(self.practice))
        elif isinstance(items, dict):  # {"sample": n, "seed": s, "category": c, "min_length": a, "max_length": b}
            df = self.practice
            mask = np.ones(len(df), dtype=bool)
            if "category" in items:
                mask &= (df["category"] == items["category"]).to_numpy()
            if "min_length" in items:
                mask &= (df["length"] >= int(items["min_length"])).to_numpy()
            if "max_length" in items:
                mask &= (df["length"] <= int(items["max_length"])).to_numpy()
            pool = np.flatnonzero(mask)
            n = min(int(items.get("sample", len(pool))), len(pool))
            idx = np.sort(np.random.default_rng(int(items.get("seed", 0))).choice(pool, size=n, replace=False))
        else:
            missing = [i for i in items if i not in self.by_id]
            if missing:
                raise RequestError(f"{len(missing)} unknown practice item ids, e.g. {missing[:3]}")
            idx = np.array([self.by_id[i] for i in items])
        origins = req.get("origins", HORIZON)
        origins = [origins] if isinstance(origins, int) else list(origins)
        if any((not isinstance(o, int)) or o < HORIZON for o in origins):
            raise RequestError(f"every origin must be an integer >= {HORIZON} (the target must lie inside the practice history)")
        ids, ctxs, ys, ors, cats = [], [], [], [], []
        skipped = 0
        for o in origins:
            for i in idx:
                h = self.practice["history"].iat[i]
                cut = len(h) - o
                if cut < MIN_CONTEXT:
                    skipped += 1
                    continue
                ids.append(self.practice["item_id"].iat[i])
                ctxs.append(h[:cut])
                ys.append(h[cut:cut + HORIZON])
                ors.append(o)
                cats.append(self.practice["category"].iat[i])
        return {"ids": ids, "contexts": ctxs, "y": np.array(ys) if ys else np.zeros((0, HORIZON)),
                "origins": np.array(ors), "categories": np.array(cats), "skipped_short": skipped}

    # ------------------------------------------------------------- diagnostics
    @staticmethod
    def _diagnostics(ctxs, y, q, scale) -> dict:
        """Behaviour summaries in units of each window's seasonal error (scale-free)."""
        med = q[..., 4]
        last = np.array([c[-1] for c in ctxs])
        slope_ctx = np.array([(c[-1] - c[-min(len(c), 6)]) / max(1, min(len(c), 6) - 1) for c in ctxs])
        s = np.where(scale > 0, scale, np.nan)[:, None]   # constant histories have no scale
        steps = np.arange(1, y.shape[1] + 1)
        f_slope = ((med - last[:, None]) / steps).mean(axis=1)
        y_slope = ((y - last[:, None]) / steps).mean(axis=1)
        inside = (y >= q[..., 0]) & (y <= q[..., 8])
        has_slope = np.abs(slope_ctx) > 1e-9 * np.maximum(1.0, np.abs(last))
        with np.errstate(divide="ignore", invalid="ignore"):
            return {
                "median_bias_in_scale_units_mean": float(np.nanmean((med - y) / s)),
                "median_bias_in_scale_units_median": float(np.nanmedian(np.nanmean((med - y) / s, axis=1))),
                "coverage_10_90": float(inside.mean()),
                "mean_width_10_90_in_scale_units": float(np.nanmean((q[..., 8] - q[..., 0]) / s)),
                "forecast_slope_over_recent_slope_median": float(np.nanmedian(np.where(has_slope, f_slope / slope_ctx, np.nan))),
                "actual_slope_over_recent_slope_median": float(np.nanmedian(np.where(has_slope, y_slope / slope_ctx, np.nan))),
                "share_median_below_actual": float(np.mean(med < y)),
                "windows_with_zero_scale": int(np.sum(~(scale > 0))),
            }

    def _score(self, w: dict, q: np.ndarray) -> tuple[dict, dict]:
        scale = np.array([metrics.seasonal_error(c) for c in w["contexts"]])
        ps = metrics.per_series(w["y"], q, scale)
        return ps, {**metrics.summarize(ps), **self._diagnostics(w["contexts"], w["y"], q, scale)}

    def _breakdown(self, w, ps_new, ps_ref) -> dict:
        out = {}
        keys = {"category": w["categories"], "context_length": np.array([_bucket(len(c)) for c in w["contexts"]])}
        if len(set(w["origins"].tolist())) > 1:
            keys["origin"] = w["origins"].astype(str)
        for kname, lab in keys.items():
            out[kname] = {}
            for v in sorted(set(lab.tolist())):
                m = lab == v
                if m.sum() < 2:
                    continue
                sub = lambda ps: {k: a[m] for k, a in ps.items()}
                if ps_ref is None:
                    out[kname][v] = metrics.summarize(sub(ps_new))
                else:
                    p = metrics.paired(sub(ps_new), sub(ps_ref))
                    out[kname][v] = {k: round(p[k], 5) if isinstance(p[k], float) else p[k]
                                     for k in ("n", "crps_ref", "crps_new", "crps_rel_change_pct", "crps_diff_se",
                                               "mase_ref", "mase_new", "mase_diff", "mase_diff_se")}
        return out

    # ---------------------------------------------------------------- requests
    def run(self, req: dict, k: int) -> dict:
        t0 = time.time()
        kind = req.get("type")
        out_dir = self.work / f"fwd_{k}"
        if out_dir.exists():  # leftovers of a refused or failed request with the same number
            shutil.rmtree(out_dir)
        if kind == "forecast":
            res = self._forecast(req, out_dir)
        elif kind == "internals":
            res = self._internals(req, out_dir)
        elif kind == "probe":
            res = self._probe(req, out_dir)
        else:
            raise RequestError('"type" must be "forecast", "internals" or "probe"')
        torch.cuda.empty_cache()  # give reserved GPU memory back, so other jobs (baselines) can share the GPU
        res["seconds"] = round(time.time() - t0, 1)
        res["files"] = f"/work/fwd_{k}/"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "summary.json").write_text(json.dumps(res, indent=1))
        return res

    def _forecast(self, req, out_dir):
        which = req.get("model", "both")
        if which not in ("original", "edited", "both"):
            raise RequestError('"model" must be "original", "edited" or "both"')
        w = self._windows(req)
        n = len(w["ids"])
        if n == 0:
            raise RequestError("no windows: check items / origins")
        if n > MAX_WINDOWS:
            raise RequestError(f"{n} windows > {MAX_WINDOWS} per model")
        edits = self.load_edits() if which in ("edited", "both") else {}
        if which in ("edited", "both") and not edits:
            raise RequestError("there is no current edit (/work/edited is empty)")
        models = ["original", "edited"] if which == "both" else [which]
        out_dir.mkdir(parents=True, exist_ok=True)
        res = {"type": "forecast", "windows": n, "skipped_too_short": w["skipped_short"],
               "edited_tensors": sorted(edits) if edits else [], "models": {}}
        ps_all = {}
        for m in models:
            self._use(m, edits)
            q = self.fc.forecast(w["contexts"], HORIZON)
            ps, summ = self._score(w, q)
            ps_all[m] = ps
            res["models"][m] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in summ.items()}
            np.savez_compressed(out_dir / f"forecast_{m}.npz", item_id=np.array(w["ids"]), origin=w["origins"],
                                category=w["categories"], context_length=np.array([len(c) for c in w["contexts"]]),
                                y=w["y"], q=q.astype(np.float32), ql_sum=ps["ql_sum"], abs_y=ps["abs_y"],
                                mase=ps["mase"])
        if which == "both":
            p = metrics.paired(ps_all["edited"], ps_all["original"])
            res["paired_edited_minus_original"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in p.items()}
            res["breakdown"] = self._breakdown(w, ps_all["edited"], ps_all["original"])
        else:
            res["breakdown"] = self._breakdown(w, ps_all[models[0]], None)
        self.fc.set_edits(None)
        return res

    def _probe(self, req, out_dir):
        which = req.get("model", "original")
        series = req.get("series")
        if not isinstance(series, list) or not series:
            raise RequestError('"series" must be a non-empty list of number lists')
        if len(series) > MAX_PROBE_SERIES:
            raise RequestError(f"at most {MAX_PROBE_SERIES} series")
        ctxs = [np.asarray(s, dtype=np.float64) for s in series]
        if any(len(c) < 1 or len(c) > MAX_PROBE_LEN or not np.isfinite(c).all() for c in ctxs):
            raise RequestError(f"each series needs 1..{MAX_PROBE_LEN} finite values")
        horizon = int(req.get("horizon", HORIZON))
        if not 1 <= horizon <= 128:
            raise RequestError("horizon must be 1..128")
        edits = self.load_edits() if which in ("edited", "both") else {}
        models = ["original", "edited"] if which == "both" else [which]
        out_dir.mkdir(parents=True, exist_ok=True)
        res = {"type": "probe", "series": len(ctxs), "horizon": horizon, "models": {}}
        for m in models:
            self._use(m, edits)
            q = self.fc.forecast(ctxs, horizon)
            np.save(out_dir / f"probe_{m}.npy", q.astype(np.float32))
            res["models"][m] = {"saved": f"probe_{m}.npy (series, horizon, 9 quantiles 0.1..0.9)"}
            if "targets" in req:
                y = np.asarray(req["targets"], dtype=np.float64)
                if y.shape != (len(ctxs), horizon):
                    raise RequestError("targets must have shape (series, horizon)")
                scale = np.array([metrics.seasonal_error(c) if len(c) > 1 else 1.0 for c in ctxs])
                res["models"][m].update(metrics.summarize(metrics.per_series(y, q, scale)))
        self.fc.set_edits(None)
        return res

    def _internals(self, req, out_dir):
        which = req.get("model", "original")
        if which not in ("original", "edited"):
            raise RequestError('"model" must be "original" or "edited" for internals')
        cap = req.get("capture", {})
        L = self.fc.module.x
        def layers(key):
            v = cap.get(key, [])
            v = list(range(L + 1 if key == "resid" else L)) if v == "all" else v
            bad = [l for l in v if not isinstance(l, int) or not 0 <= l <= (L if key == "resid" else L - 1)]
            if bad:
                raise RequestError(f"{key}: bad layer indices {bad[:5]} (resid 0..{L}, others 0..{L-1})")
            return v
        resid, mlp, attn_out, attn_probs = layers("resid"), layers("mlp"), layers("attn_out"), layers("attn_probs")
        heads = bool(cap.get("heads", False))
        allpos = req.get("positions", "last") == "all"
        if "series" in req:
            ctxs = [np.asarray(s, dtype=np.float64) for s in req["series"]]
            w = {"ids": [f"custom_{i}" for i in range(len(ctxs))], "contexts": ctxs, "y": None,
                 "origins": np.zeros(len(ctxs), dtype=int), "categories": np.array(["custom"] * len(ctxs))}
        else:
            w = self._windows(req)
        n = len(w["contexts"])
        lim = MAX_INTERNAL_ALLPOS if allpos else MAX_INTERNAL_WINDOWS
        if n == 0 or n > lim:
            raise RequestError(f"internals: 1..{lim} windows allowed (got {n})")
        if attn_probs and n > MAX_ATTN_PROBS:
            raise RequestError(f"attn_probs: at most {MAX_ATTN_PROBS} windows")
        if any(len(c) > MAX_PROBE_LEN for c in w["contexts"]):
            raise RequestError(f"series longer than {MAX_PROBE_LEN}")
        edits = self.load_edits() if which == "edited" else {}
        self._use(which, edits)
        mod = self.fc.module
        store: dict[str, list] = {}
        hooks = []
        pick = (lambda t: t) if allpos else (lambda t: t[:, -1])

        def keep(key, t):
            store.setdefault(key, []).append(pick(t).detach().float().cpu())

        if 0 in resid:
            hooks.append(mod.tokenizer.register_forward_hook(lambda m, i, o: keep("resid_0", o)))
        for l in range(L):
            layer = mod.stacked_xf[l]
            if l + 1 in resid:
                hooks.append(layer.register_forward_hook(lambda m, i, o, l=l: keep(f"resid_{l+1}", o[0])))
            if l in mlp:
                hooks.append(layer.ff1.register_forward_hook(lambda m, i, o, l=l: keep(f"mlp_{l}", i[0])))
            if l in attn_out:
                hooks.append(layer.post_attn_ln.register_forward_hook(lambda m, i, o, l=l: keep(f"attn_out_{l}", o)))
            if l in attn_probs:
                orig_fn = layer.attn.attention_fn
                def probs_fn(query, key, value, mask=None, l=l, orig_fn=orig_fn):
                    w_ = torch.einsum("bqhd,bkhd->bhqk", query, key)
                    if mask is not None:
                        w_ = torch.where(mask, w_, -torch.finfo(w_.dtype).max / 2)
                    p = torch.softmax(w_, dim=-1)
                    store.setdefault(f"attn_probs_{l}", []).append(p.detach().float().cpu())
                    return orig_fn(query, key, value, mask=mask)
                layer.attn.attention_fn = probs_fn
                hooks.append(type("H", (), {"remove": lambda self, layer=layer, f=orig_fn: setattr(layer.attn, "attention_fn", f)})())
        if heads:
            hooks.append(mod.output_projection_point.hidden_layer.register_forward_hook(lambda m, i, o: keep("head_point_hidden", torch.nn.functional.silu(o))))
            hooks.append(mod.output_projection_quantiles.hidden_layer.register_forward_hook(lambda m, i, o: keep("head_quantile_hidden", torch.nn.functional.silu(o))))
        try:
            q = self.fc.forecast(w["contexts"], HORIZON)
        finally:
            for h in hooks:
                h.remove()
            self.fc.set_edits(None)
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = {}
        # TimesFM pads every batch to 1,024 rows with dummy series: keep only the real rows of each batch
        real = [min(BATCH, n - s) for s in range(0, n, BATCH)]
        for key, chunks in store.items():
            # chunks alternate per batch: x then -x (force_flip_invariance); regroup to (n, 2, ...)
            assert len(chunks) == 2 * len(real), (key, len(chunks), len(real))
            xs = [c[:real[j]] for j, c in enumerate(chunks[0::2])]
            mxs = [c[:real[j]] for j, c in enumerate(chunks[1::2])]
            if key.startswith("attn_probs"):
                arr = [np.stack([a.numpy(), b.numpy()], axis=1) for a, b in zip(xs, mxs)]
                np.savez_compressed(out_dir / f"{key}.npz", *arr)
                saved[key] = "npz with one array per batch of 1,024: (batch, 2 [x, -x], heads, q_patch, k_patch)"
                continue
            if allpos:
                # batches can have different patch counts: left-pad with NaN to the longest (inputs are left-padded)
                T = max(c.shape[1] for c in xs)
                padl = lambda c: torch.nn.functional.pad(c, (0, 0, T - c.shape[1], 0), value=float("nan"))
                a = torch.cat([padl(c) for c in xs]).numpy()
                b = torch.cat([padl(c) for c in mxs]).numpy()
                np.save(out_dir / f"{key}.npy", np.stack([a, b], axis=1).astype(np.float32))
                saved[key] = (f"{key}.npy (n, 2 [x, -x], {T} patches, {a.shape[-1]}); the last patch is the newest; "
                              "patches before a series starts are fully masked padding (NaN where the batch was shorter)")
            else:
                a = torch.cat(xs).numpy()
                b = torch.cat(mxs).numpy()
                np.save(out_dir / f"{key}.npy", np.stack([a, b], axis=1).astype(np.float16 if a.shape[-1] > 2000 else np.float32))
                saved[key] = f"{key}.npy (n, 2 [x, -x], {a.shape[-1]}) at the last patch"
        meta = {"item_id": w["ids"], "origin": w["origins"].tolist(), "category": w["categories"].tolist(),
                "context_length": [len(c) for c in w["contexts"]]}
        (out_dir / "meta.json").write_text(json.dumps(meta))
        np.save(out_dir / "forecast_q.npy", q.astype(np.float32))
        if w["y"] is not None:
            np.save(out_dir / "y.npy", w["y"])
        return {"type": "internals", "model": which, "windows": n, "saved": saved,
                "also": "meta.json (ids, origins, lengths), forecast_q.npy (n, 6, 9), y.npy (targets)"}
