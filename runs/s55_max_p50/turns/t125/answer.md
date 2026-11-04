The per-length breakdown shows a weakness that the overall −15% hides. Windows with context length ≤ 40 improve by about 16–17% in CRPS, but those with 41–80 values improve only 2.7%, and the 84 windows with more than 80 values get 7.8% worse. The edit assumes one drift-extrapolation factor for all lengths, whereas the original model already extrapolates long histories. I'll rebuild the window features (context, whole-context drift, recent slopes, volatility) and check how much of the whole-context drift the original forecasts, the v3a forecasts and the actual values each carry, by context-length bin.

```python
# Per-window features for fwd_10 windows; drift-fraction (original / v3a / actual) by context-length bin
import numpy as np, pandas as pd
hist = dict(zip(PRACTICE_.item_id, PRACTICE_.history))
ids = z['item_id']; org = z['origin']; Ls = z['context_length']
N = len(ids)
qe = z['q'].astype(np.float64); qo = zo['q'].astype(np.float64); Y = z['y']
ctxs = [hist[i][:len(hist[i])-k] for i,k in zip(ids,org)]
assert all(len(c)==L for c,L in zip(ctxs,Ls))
# check targets
assert all(np.allclose(hist[i][len(hist[i])-k:len(hist[i])-k+6], y) for i,k,y in zip(ids[:200],org[:200],Y[:200]))
qs = np.arange(1,10)/10
def crps_w(q, y):  # per-window sum over h and q-levels of QL (mean over q applied later)
    d = y[:,:,None]-q
    ind = (y[:,:,None] <= q).astype(float)
    return (2*np.abs(d*(ind-qs[None,None,:]))).sum(axis=(1,2))/9
print('check crps', crps_w(qe,Y).sum()/np.abs(Y).sum(), z['ql_sum'].sum()/z['abs_y'].sum())
# features in sigma units
mu = np.array([c.mean() for c in ctxs]); sd = np.array([c.std() for c in ctxs]); last = np.array([c[-1] for c in ctxs])
first = np.array([c[0] for c in ctxs])
def feat(c):
    L=len(c); u=(c-c.mean())/c.std()
    d=np.diff(u)
    k=min(L,32); t=np.arange(k)-(k-1)/2; ols=(t*u[-k:]).sum()/(t*t).sum()
    k10=min(L,10); t10=np.arange(k10)-(k10-1)/2; ols10=(t10*u[-k10:]).sum()/(t10*t10).sum()
    return [ (u[-1]-u[0])/(L-1), ols, ols10, d[-1], d[-2], d.std(), np.abs(d).mean(), (u[-1]-u[-6])/5 ]
F = np.array([feat(c) for c in ctxs])
cols = ['dall','ols32','ols10','d1','d2','vol','mad','s5']
Fd = pd.DataFrame(F, columns=cols); Fd['L']=Ls; Fd['split']=[split_of(i) for i in ids]
Fd['origin']=org; Fd['cat']=z['category']
# sigma-unit change from last for original/edited medians and actual
Mo = (qo[:,:,4]-last[:,None])/sd[:,None]; Me=(qe[:,:,4]-last[:,None])/sd[:,None]; Ya=(Y-last[:,None])/sd[:,None]
h = np.arange(1,7)[None,:]
def frac(M, dall):  # regression through origin of M on h*dall, pooled over h
    x = (h*dall[:,None]).ravel(); y = M.ravel()
    return (x*y).sum()/(x*x).sum()
bins = [(13,16),(17,20),(21,26),(27,32),(33,40),(41,60),(61,80),(81,300)]
rows=[]
for lo,hi in bins:
    m=(Fd.L>=lo)&(Fd.L<=hi); d=Fd.dall.values[m]
    rows.append((f'{lo}-{hi}', int(m.sum()), frac(Mo[m],d), frac(Me[m],d), frac(Ya[m],d),
                 crps_w(qo[m],Y[m]).sum()/np.abs(Y[m]).sum(), crps_w(qe[m],Y[m]).sum()/np.abs(Y[m]).sum()))
print(pd.DataFrame(rows, columns=['L','n','orig_frac','v3a_frac','actual_frac','crps_o','crps_e']).round(3).to_string())
```