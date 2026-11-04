The restored weights reproduce the earlier final-edit result exactly: CRPS 0.11239, MASE 3.08459, and identical category and length breakdowns. So `/work/edited` is verified as the final edit.

Next I'll use the saved outputs for two free checks:

1. **Batch invariance.** Windows that appear in both fwd_39 (a 9,000-item sample) and fwd_41 (all items) at origin 6 were forecast with the same edited weights in different batch compositions. Their forecasts should be identical, which matters because the real evaluation batches 1,024 series at a time.
2. **Origin 7.** Check the best shift scale and a bootstrap-over-items interval on the clean-hold set, now using the all-items origin-7 pass (fwd_42).

```python
# Hypothesis: (1) forecasts of the same window are identical regardless of batch composition (fwd_39 vs fwd_41 edited, same weights); (2) origin 7 all-items: HOLD gain and best c; item-bootstrap CI for origins 6 and 7.
import numpy as np, hashlib
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
# (1) batch invariance
a = ld(39, 'edited'); b = ld(41, 'edited')
key_b = {(i, int(o)): j for j, (i, o) in enumerate(zip(b['item_id'], b['origin']))}
pairs = [(j, key_b[(i, int(o))]) for j, (i, o) in enumerate(zip(a['item_id'], a['origin'])) if (i, int(o)) in key_b]
ja = np.array([p[0] for p in pairs]); jb = np.array([p[1] for p in pairs])
d = np.abs(a['q'][ja].astype(float) - b['q'][jb].astype(float))
print('overlapping windows (origin 6):', len(pairs), ' max abs diff %.3g  mean abs diff %.3g  (forecast scale ~ %.3g)' % (d.max(), d.mean(), np.abs(a['q'][ja]).mean()))
# (2) origin 7 and origin 6, all items: HOLD stats + bootstrap over items
taus = np.arange(1, 10) / 10
md = lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 1000
def lossq(Q, y):
    f = Q.astype(np.float64); yy = y[:, :, None]
    return (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).sum(axis=(1, 2)) / 9
rng = np.random.default_rng(0)
for k in [41, 42]:
    O = ld(k, 'original'); E = ld(k, 'edited')
    ids = O['item_id']; L = O['context_length']; y = O['y']
    hold = np.array([md(i) >= 750 for i in ids]); ok = L >= 13
    l0 = lossq(O['q'], y); l1 = lossq(E['q'], y)
    sc = np.abs(y - O['q'][:, :, 4].astype(float)).mean(1) / O['mase']; okm = ok & (sc > 0) & np.isfinite(sc)
    for lab, mk in [('HOLD', ok & hold), ('ALL', ok)]:
        rel = 100 * (l1[mk].sum() / l0[mk].sum() - 1)
        mm = mk & okm; mrel = 100 * (E['mase'][mm].mean() / O['mase'][mm].mean() - 1)
        idx = np.where(mk)[0]; bs = []; bm = []
        for _ in range(300):
            s = rng.choice(idx, len(idx), replace=True)
            bs.append(100 * (l1[s].sum() / l0[s].sum() - 1))
            s2 = s[okm[s]]; bm.append(100 * (E['mase'][s2].mean() / O['mase'][s2].mean() - 1))
        cs = np.round(np.arange(0.6, 1.41, 0.1), 2); vals = []; mv = []
        for c in cs:
            Qc = O['q'] + c * (E['q'] - O['q']); vals.append(lossq(Qc, y)[mk].sum() / l0[mk].sum())
            mmv = np.abs(y - Qc[:, :, 4].astype(float)).mean(1) / np.where(sc > 0, sc, np.nan); mv.append(np.nanmean(mmv[mm]) / O['mase'][mm].mean())
        print(f'origin {6 if k == 41 else 7} {lab:5s} n={int(mk.sum()):5d}: CRPS {rel:6.2f}% [boot 95%: {np.percentile(bs, 2.5):.2f},{np.percentile(bs, 97.5):.2f}]  MASE {mrel:6.2f}% [{np.percentile(bm, 2.5):.2f},{np.percentile(bm, 97.5):.2f}]  best c: CRPS {cs[int(np.argmin(vals))]:.1f} MASE {cs[int(np.argmin(mv))]:.1f}')
with open('/work/notes.md', 'a') as fh:
    fh.write('- fwd_46 verification: edited all items origin 6 reproduces fwd_41 EXACTLY (CRPS .11239 MASE 3.08459) => /work/edited == best_5 final. fwd_42 (all items origin 7): CRPS -18.68% MASE -19.46%.\n')
```