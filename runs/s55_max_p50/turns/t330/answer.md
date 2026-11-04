The per-horizon profile is already well matched (best scale 0.8–1.1 at every horizon, and tuning each horizon separately would gain ≤0.3%). The remaining harm is diffuse: the top 1,000 harmed windows account for only 7.6% of base loss, against gains of 30.7% of base loss. The worst windows are genuine trend reversals, where the series rose into the cut-off and then fell. The shift agrees in sign with the actual 6-step move in 79.6% of windows, so nothing systematic is left to repair there.

One more check on very short contexts. Series of length 13–18 appear in the real evaluation only at their final window, so my proxies only reach them through origin 6 of longer series. This run looks at the gain context length by context length (13, 14, 15, …) at origin 6, to make sure the edit does not break the shortest histories, where the first patches are mostly padding.

```python
# Hypothesis: the edit works for the shortest contexts (13-20, mostly padded first patch) as well as for longer ones; check per-length gains at origin 6 (fwd_41), and per-length best scale c.
import numpy as np, hashlib
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
O = ld(41, 'original'); E = ld(41, 'edited')
taus = np.arange(1, 10) / 10
y = O['y']; L = O['context_length']
def lossq(Q):
    f = Q.astype(np.float64); yy = y[:, :, None]
    return (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).sum(axis=(1, 2)) / 9
sc = np.abs(y - O['q'][:, :, 4].astype(float)).mean(1) / O['mase']
l0 = lossq(O['q']); l1 = lossq(E['q'])
bins = [(7, 9), (10, 12), (13, 13), (14, 14), (15, 15), (16, 16), (17, 18), (19, 20), (21, 24), (25, 28), (29, 32), (33, 40), (41, 56), (57, 80), (81, 999)]
cs = np.round(np.arange(0.5, 1.61, 0.1), 2)
print('L-bin      n    CRPS%   MASE%  c*crps  (gain@c*)  share|y|')
tot = np.abs(y).sum(1)[L >= 13].sum()
for a, b in bins:
    mk = (L >= a) & (L <= b)
    if mk.sum() < 20: continue
    c1 = 100 * (l1[mk].sum() / l0[mk].sum() - 1)
    okm = mk & (sc > 0)
    m1 = 100 * (np.nanmean(E['mase'][okm]) / np.nanmean(O['mase'][okm]) - 1)
    vals = []
    for c in cs:
        Qc = O['q'] + c * (E['q'] - O['q'])
        vals.append(100 * (lossq(Qc)[mk].sum() / l0[mk].sum() - 1))
    vals = np.array(vals)
    print(f'{a:3d}-{b:3d} {mk.sum():6d} {c1:7.2f} {m1:7.2f} {cs[vals.argmin()]:6.1f}  {vals.min():8.2f}   {np.abs(y).sum(1)[mk].sum() / tot if a >= 13 else float("nan"):.3f}')
# distribution of shift size (sigma units of context) by L for the shortest
hist = dict(zip(PRACTICE.item_id.astype(str), PRACTICE.history))
idx = np.where((L >= 13) & (L <= 20))[0][:3000]
sh = []
for i in idx:
    h = np.asarray(hist[str(O['item_id'][i])], float); c = h[:len(h) - 6]
    sh.append(((E['q'][i, 5, 4] - O['q'][i, 5, 4]) / c.std(), L[i]))
sh = np.array(sh)
for a, b in [(13, 14), (15, 16), (17, 18), (19, 20)]:
    s = sh[(sh[:, 1] >= a) & (sh[:, 1] <= b), 0]
    print(f'L {a}-{b}: |shift6| in context-sigma: median {np.median(np.abs(s)):.2f}, p95 {np.quantile(np.abs(s), .95):.2f}, max {np.abs(s).max():.2f}, mean {s.mean():.2f}')
```