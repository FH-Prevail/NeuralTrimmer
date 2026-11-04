The check results:

- **Emulation validity:** scaling the realized shift offline reproduces the real lam 0.85 run almost exactly (−19.33% vs −19.32%). It slightly under-predicts the benefit at lam 0.5 and clearly under-predicts it at lam 1.2, because the shift saturates through the layer's RMSNorm. The offline sweep is therefore reliable near lam 0.7–0.85 but not far from it.
- **Origin 6 on the clean-hold set (n=3,620, L≥13):** CRPS −18.6% (se 1.0), MASE −20.9% (se 0.7). The non-hold part gives −20.5%/−23.3%, so the in-sample gap is about 2 points.
- **Best strength at origin 6:** the best scale is c = 1.0 for CRPS and 1.1 for MASE, so lam 0.7 is optimal at the most test-like origin.

Before deciding anything else, I'll look for any systematic residual weakness in the origin-6 forecasts, since all of them are saved per window. This run does two things:

1. Finds the best scale for the shift at each horizon separately, to see whether the realized horizon profile is right.
2. Lists the worst-harmed windows and how concentrated the harm is, to see what they have in common.

```python
# Hypothesis: (a) realized horizon profile of the shift is near-optimal (per-h best c ~1); (b) remaining harm is concentrated in a few identifiable window types (e.g. tight-fan/low-vol, last-value outliers). Offline on fwd_41 (origin 6, all items).
import numpy as np, hashlib
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
O = ld(41, 'original'); E = ld(41, 'edited')
taus = np.arange(1, 10) / 10
md = lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 1000
m5 = np.array([md(i) for i in O['item_id']]); hold = m5 >= 750
L = O['context_length']; ok = L >= 13
y = O['y']
def loss_h(Q):   # (n,6): per-window per-horizon mean over quantiles
    f = Q.astype(np.float64); yy = y[:, :, None]
    return (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).mean(axis=2)
l0h = loss_h(O['q']); l1h = loss_h(E['q'])
cs = np.round(np.arange(0.0, 1.81, 0.1), 2)
print('per-horizon best c (shift scaling at that horizon only), CRPS:')
for lab, mk in [('HOLD', ok & hold), ('ALL', ok)]:
    out = []
    for h in range(6):
        vals = []
        for c in cs:
            Qc = O['q'][:, h:h + 1, :] + c * (E['q'][:, h:h + 1, :] - O['q'][:, h:h + 1, :])
            f = Qc.astype(np.float64)[:, 0, :]; yy = y[:, h:h + 1]
            l = (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).mean(1)
            vals.append(l[mk].sum())
        vals = np.array(vals); i1 = list(cs).index(1.0)
        out.append((cs[vals.argmin()], 100 * (vals.min() / vals[i1] - 1)))
    print(lab, ' '.join(f'h{h + 1}: c*={c:.1f} (gain vs c=1: {g:.2f}%)' for h, (c, g) in enumerate(out)))
# ---- worst harmed windows
hist = dict(zip(PRACTICE.item_id.astype(str), PRACTICE.history))
d = (l1h - l0h).sum(1)   # per-window loss change (sum over h of mean-over-q)
tot0 = l0h.sum(1)[ok].sum()
dok = np.where(ok, d, 0)
order = np.argsort(-dok)
print('total CRPS change (ok windows): %.4f of base %.4f  -> %.2f%%' % (d[ok].sum(), tot0, 100 * d[ok].sum() / tot0))
pos = d[ok][d[ok] > 0].sum(); neg = d[ok][d[ok] < 0].sum()
print('sum of harms %.4f (%.2f%% of base), sum of gains %.4f (%.2f%% of base)' % (pos, 100 * pos / tot0, neg, 100 * neg / tot0))
for top in [10, 50, 200, 1000]:
    print(f'top {top} harmed windows: {100 * dok[order[:top]].sum() / tot0:.2f}% of base loss')
print('rank item cat L | harm%base | shift6(sigma) act6(sigma) last-vs-prev6(sigma) vol | y-level')
for r in range(15):
    i = order[r]
    h = np.asarray(hist[str(O['item_id'][i])], float); c = h[:len(h) - 6]; sd = c.std()
    sh = (E['q'][i, 5, 4] - O['q'][i, 5, 4]) / sd; act = (y[i, 5] - c[-1]) / sd
    mv = (c[-1] - c[-7]) / sd if len(c) > 7 else np.nan
    vol = np.diff(c / sd).std()
    print(f'{r:3d} {O["item_id"][i]:>6s} {O["category"][i][:5]:5s} {L[i]:3d} | {100 * d[i] / tot0:5.3f} | {sh:6.2f} {act:6.2f} {mv:6.2f} {vol:5.2f} | {np.abs(y[i]).sum():.3g}')
# harm concentration by category of window type: sign agreement of shift with actual move
sh6 = (E['q'][:, 5, 4] - O['q'][:, 5, 4]).astype(float)
act6 = y[:, 5] - np.array([np.asarray(hist[str(i)], float)[len(hist[str(i)]) - 7] for i in O['item_id']])
agree = np.sign(sh6) == np.sign(act6)
print('shift sign agrees with actual 6-step move in %.1f%% of windows (L>=13)' % (100 * agree[ok].mean()))
```