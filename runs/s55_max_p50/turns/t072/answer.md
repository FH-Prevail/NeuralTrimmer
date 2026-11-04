Two clear signals. First, on top of the edit, an extra c ≈ 0.3–0.4 on the slope term still helps (CRPS 0.1223 → 0.1191, MASE 3.46 → 3.36), so the dose should go up from the realized ~0.4 to ~0.75. Second, the best extra amount is larger for noisy trends (0.5–0.6) than for monotone ones (0.2), which fits the gating story. The edited model's 10–90% coverage is still only 0.72 → 0.51 across h = 1..6, and P(y ≤ median) is 0.34 at h = 6. Before deciding on the next design, I'll test offline whether other odd features of the context carry usable signal beyond the slope: the last value's distance from the mean (the "mean-reversion" term), the recent slope, and the last difference. I'll fit on half of the EXPL items and test on the other half.

```python
import numpy as np
from collections import defaultdict
ok_ = ok6.copy()
sdw = np.where(W6.sd.values>0, W6.sd.values, np.inf)
mu6 = np.array([c.mean() for c in ctx6])
f_med = Qe6[:,:,4]
Rres = (Y6 - f_med)/sdw[:,None]                      # residual in sigma units, (n,6)
def sl(c,m): m=min(m,len(c)-1); return (c[-1]-c[-1-m])/m
feat = {
 'h*osl' : lambda j: np.arange(1,7)*osl6[j]/sdw[j],
 'h*d3'  : lambda j: np.arange(1,7)*sl(ctx6[j],3)/sdw[j],
 'h*d1'  : lambda j: np.arange(1,7)*sl(ctx6[j],1)/sdw[j],
 'h*dall': lambda j: np.arange(1,7)*W6.dall.values[j]/sdw[j],
 'lastn' : lambda j: np.ones(6)*(ctx6[j][-1]-mu6[j])/sdw[j],
 'h*lastn': lambda j: np.arange(1,7)*(ctx6[j][-1]-mu6[j])/sdw[j],
}
idxs = np.where(ok_)[0]
F = {k: np.stack([fn_(j) for j in idxs]) for k,fn_ in feat.items()}     # (m,6)
R_ = Rres[idxs]
lo_,hi_ = np.quantile(R_,[0.02,0.98]); Rw = np.clip(R_,lo_,hi_)
ids_ = W6.item_id.values[idxs]; rngs = np.random.RandomState(5)
ui = np.unique(ids_); halfA = set(rngs.choice(ui, len(ui)//2, replace=False))
inA = np.array([i in halfA for i in ids_])
def fit(keys, mask):
    X = np.stack([F[k][mask].ravel() for k in keys],1); y = Rw[mask].ravel()
    b,*_ = np.linalg.lstsq(X,y,rcond=None); return b
def eval_posthoc(keys,b,mask):
    adj = sum(b[i]*F[k][mask] for i,k in enumerate(keys))*sdw[idxs][mask][:,None]
    Qc = Qe6[idxs][mask] + adj[:,:,None]
    return score(Y6[idxs][mask], Qc, sc6[idxs][mask])
base_hold = score(Y6[idxs][~inA], Qe6[idxs][~inA], sc6[idxs][~inA])
print('holdout base (edited):', np.round(base_hold,4))
for keys in (['h*osl'],['h*dall'],['h*d3'],['h*osl','lastn'],['h*osl','h*lastn'],['h*osl','h*d1'],['h*osl','h*d3','h*d1','lastn'],['h*osl','h*d3','h*d1','h*dall','lastn','h*lastn']):
    b = fit(keys, inA); r = eval_posthoc(keys,b,~inA)
    print(keys, 'coef', np.round(b,3), ' holdout CRPS/MASE', np.round(r,4))
```