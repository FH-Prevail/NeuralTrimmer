Knocking out just 10 of MLP19's 1,280 neurons on the original network pushes the model further into the failure state:

| Metric | Original | 10-neuron ablation |
|---|---|---|
| CRPS | 0.1385 | 0.1565 (+13.0%, se 0.2%) |
| MASE | 3.916 | 4.552 (+16.3%) |
| Forecast slope relative to recent slope | 0.24 | −0.10 |
| Share of medians below actual | 0.71 | 0.78 |

Windows got worse in 12,732 of 18,000, and every category and context-length bin except >80 got worse. Next I'll compare the observed change in extrapolation with the model's prediction by trend regularity, and then install the 30-neuron dose. This run does the following:

1. Computes, for original versus ablated forecasts, the regression slope of the forecast's 6-step change on the context's trend drift, for clean, irregular and finer regularity bins. The prediction is −0.465 for clean and −0.136 for irregular.
2. Installs the 30-neuron ablation for the dose-response pass.

```python
# Hypothesis: observed change in extrapolation slope (C6 on 6-step trend drift) after ablating gate10 ~ predicted (-0.465 clean, -0.136 noisy), and gate-dependence (clean vs irregular contrast) shrinks. Then install gate30 for dose-response.
import numpy as np, json, torch
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
hist = dict(zip(PRACTICE.item_id.astype(str), PRACTICE.history))
O = ld(43, 'original'); A10 = ld(43, 'edited')
ids = O['item_id']; org = O['origin']; N = len(ids)
sl = np.zeros(N); dn = np.zeros(N); sdv = np.zeros(N); lastv = np.zeros(N); Lw = np.zeros(N, int)
for i in range(N):
    h = np.asarray(hist[str(ids[i])], float); c = h[:len(h) - int(org[i])]
    Lw[i] = len(c); sd = c.std(); sdv[i] = sd; lastv[i] = c[-1]
    if sd <= 0 or len(c) < 4: continue
    cc_ = c[-32:] / sd; t = np.arange(len(cc_)); t = t - t.mean()
    sl[i] = 6 * (t @ (cc_ - cc_.mean())) / (t @ t)
    dd = np.diff(c); dn[i] = abs(c[-1] - c[0]) / max(np.abs(dd).sum(), 1e-12)
ok = (Lw >= 13) & (sdv > 0)
clean = ok & (dn > 0.95) & (np.abs(sl) > 0.3); noisy = ok & (dn > 0.3) & (dn < 0.8) & (np.abs(sl) > 0.3)
def C6(R): return np.where(sdv > 0, (R['q'][:, 5, 4].astype(float) - lastv) / np.where(sdv > 0, sdv, 1), 0)
def rslope(R, mk):
    c6 = C6(R); return float((c6[mk] * sl[mk]).sum() / (sl[mk] ** 2).sum())
bins = [(0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.98), (0.98, 1.01)]
def report(name, R, pred=None):
    print(f'== {name}')
    print('  slope of C6 on 6-step trend drift: clean %.3f  noisy %.3f | orig clean %.3f noisy %.3f | delta clean %.3f noisy %.3f' % (rslope(R, clean), rslope(R, noisy), rslope(O, clean), rslope(O, noisy), rslope(R, clean) - rslope(O, clean), rslope(R, noisy) - rslope(O, noisy)) + (f' | predicted delta ({-pred[0]:.3f}, {-pred[1]:.3f})' if pred else ''))
    row = []
    for a, b in bins:
        mk = ok & (dn >= a) & (dn < b) & (np.abs(sl) > 0.3)
        row.append(f'dn[{a},{b}) n={int(mk.sum())}: {rslope(O, mk):.2f}->{rslope(R, mk):.2f}')
    print('  ' + ' | '.join(row))
report('gate10 ablation (fwd_43)', A10, pred=(0.465, 0.136))
at = np.load('/work/mlp19_attr.npz'); cc = at['coef_clean']; cn = at['coef_noisy']; gate = cc - cn
sets = json.load(open('/work/ablation_sets.json'))
g10 = set(sets['gate10']); mn = np.minimum(cc, cn)
pool = np.array([k for k in np.where((cc > 0) & (cn > 0) & (np.abs(gate) < 0.5 * mn))[0] if k not in set(sets['gate30'])])
ctrl10b = pool[np.argsort(-mn[pool])[:10]]
print('ctrl10b (disjoint from gate30):', ctrl10b.tolist(), 'pred removed (clean, noisy):', round(float(cc[ctrl10b].sum()), 3), round(float(cn[ctrl10b].sum()), 3))
sets['ctrl10b'] = ctrl10b.tolist(); json.dump(sets, open('/work/ablation_sets.json', 'w'))
# install gate30
W1 = load_original('stacked_xf.19.ff1.weight').clone()
W1[:, torch.as_tensor(np.array(sets['gate30'], dtype=np.int64))] = 0
save_edit('stacked_xf.19.ff1.weight', W1)
print('edited now:', edited(), ' (gate30 installed; predicted removal clean .676 noisy .170)')
with open('/work/notes.md', 'a') as fh:
    fh.write('- fwd_43: ABLATION gate10 (zero 10 MLP19 gate neurons, original weights otherwise): CRPS +12.96% (se .24), MASE +16.3%, fwd slope/recent .24 -> -.10, share median below actual .71->.78; worse in 12732/18000 windows, all categories.\n')
```