The lag regressions show what the network gets wrong. After an up-move, the model's forecast partly reverts it, with a −0.18 coefficient on the last difference. The actual series show momentum, with coefficients of +0.5 to +0.7 on the last three differences. Summed over lags, the model's response to a uniform drift is about 0.4, against about 3 in the data. This matches the gating found above: when the diffs are irregular, the network treats the context as a noisy level and smooths it, instead of extrapolating drift. Now I'll check whether the context's slope is linearly readable from the residual stream in the late layers, using an OLS slope of the last patch in σ units. This decides whether a slope-proportional repair can be written with a simple rank-1 read and write. I'll check readability at several layers, on EXPL and CONF.

```python
import numpy as np
# OLS slope of last min(L,32) real values, in sigma(whole context) units
def ols_slope(c):
    v = c[-32:]; n=len(v)
    if n<3: return 0.0
    t = np.arange(n)-(n-1)/2
    return (t*(v-v.mean())).sum()/(t*t).sum()
osl = np.array([ols_slope(c) for c in ctx])/np.where(W.sd.values>0, W.sd.values, np.inf)
W['osl']=osl
osl2 = osl[i2]
print('corr(ns, osl) on L<=32:', np.corrcoef(W.ns.values[(W.L.values<=32)&okw], osl[(W.L.values<=32)&okw])[0,1])
single = (Lw2<=32) & ok2
expl_s = single & (~W.conf.values[i2]); conf_s = single & (W.conf.values[i2])
def norm_rows(a): return a/np.sqrt((a**2).mean(-1,keepdims=True)+1e-6)
def ridge_fit(Xtr, ytr, lam_rel=1e-2):
    xm = Xtr.mean(0); ym = ytr.mean()
    Xc = Xtr-xm
    G = Xc.T@Xc; lam = lam_rel*np.trace(G)/G.shape[0]
    b = np.linalg.solve(G+lam*np.eye(G.shape[0]), Xc.T@(ytr-ym))
    return b, xm, ym
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
res=[]
for l in (0,1,2,3,5,8,12,16,18,19,20):
    R = norm_rows(Lr[l].astype(np.float64))                      # (4096,2,1280) RMS-normalized residual (before scale)
    # odd symmetric target: +osl for pass0, -osl for pass1
    Xtr = R[expl_s].reshape(-1,1280); ytr = np.stack([osl2[expl_s], -osl2[expl_s]],1).reshape(-1)
    b,xm,ym = ridge_fit(Xtr,ytr)
    Xte = R[conf_s].reshape(-1,1280); yte = np.stack([osl2[conf_s], -osl2[conf_s]],1).reshape(-1)
    res.append((l, round(r2(ytr,(Xtr-xm)@b+ym),3), round(r2(yte,(Xte-xm)@b+ym),3)))
print('layer, R2 train, R2 conf  (decoding OLS slope in sigma units from RMS-normalised residual, single-patch windows)')
print(res)
```