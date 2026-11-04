Now I'm loading the real paired forecasts (original and v5 at lam .85) and checking that my CRPS and MASE formulas reproduce the tool's numbers. Then I'll scale the realized shift by a factor lam' (the fan translates rigidly, so q' = q_orig + lam'·(q_edit − q_orig)). I'll break the gains down by length, series scale, category and origin, and look for windows that dominate the weighted CRPS.

```python
import numpy as np, pandas as pd, json, hashlib
d = '/work/fwd_32'
zo = np.load(f'{d}/forecast_original.npz', allow_pickle=True); ze = np.load(f'{d}/forecast_edited.npz', allow_pickle=True)
print(json.load(open(f'{d}/summary.json')) if True else '')
ids = zo['item_id']; org = zo['origin']; cat = zo['category']; L = zo['context_length']; Y = zo['y'].astype(np.float64)
Qo = zo['q'].astype(np.float64); Qe = ze['q'].astype(np.float64)
taus = np.arange(1,10)/10
def qloss(Q, Y):
    f = Q; y = Y[:,:,None]
    return 2*np.abs((y-f)*((y<=f).astype(float)-taus[None,None,:]))   # (n,6,9)
lo = qloss(Qo,Y); le = qloss(Qe,Y)
absy = np.abs(Y).sum(1)
crps = lambda l, m=slice(None): l[m].sum()/(9*absy[m].sum())
print('check ql_sum', np.allclose(lo.sum((1,2)), zo['ql_sum'], rtol=1e-5), 'crps orig', crps(lo), 'edit', crps(le), 'pct', 100*(crps(le)/crps(lo)-1))
med_o = Qo[:,:,4]; med_e = Qe[:,:,4]
sc = np.abs(Y-med_o).mean(1)/np.maximum(zo['mase'],1e-12)   # MASE scale per window
mase_o = (np.abs(Y-med_o).mean(1)/sc); mase_e = (np.abs(Y-med_e).mean(1)/sc)
print('mase', mase_o.mean(), mase_e.mean(), 100*(mase_e.mean()/mase_o.mean()-1), 'check vs file', np.abs(mase_o-zo['mase']).max(), np.abs(mase_e-ze['mase']).max())
print(ids[:5], org[:5], L[:5])
m_ = np.array([int(hashlib.md5(s.encode()).hexdigest(),16)%1000 for s in ids])
hold = m_>=750
print('hold windows', hold.sum(), 'L>=13', (hold&(L>=13)).sum(), 'all L>=13', (L>=13).sum())
# realized shift rigidity: shift across quantiles per window (h=6)
dQ = Qe-Qo
print('shift std across quantiles / mean |shift| (h=6):', np.median(np.abs(dQ[:,5,:]-dQ[:,5,4:5]).mean(1)/(np.abs(dQ[:,5,4])+1e-9)))
```