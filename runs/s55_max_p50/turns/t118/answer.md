In (40,48] the realized v3a result (−1.9%) is the same as what exact features would give (−1.1%, and at best −3.6% with α=0.2). So the decode is fine and these windows are simply a regime where neither the model's own response nor the drift extrapolation is reliable. Their drift and own response agree in sign only 50% of the time, against 80% in the neighbouring bin, and they are more volatile. Before deciding about gates, I'll check what linear structure is left in v3a's residuals: ridge corrections fit on EXPL and scored on CONF, with and without per-window-type gating.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
med3=f10e['q'][:,:,4]; R3=(ye-med3)/sg[:,None]; q3=f10e['q']
def crps_v3(newq,mask): return crps_win(newq,ye)[mask].sum()/a_all[mask].sum()
b3=crps_v3(q3,te); print('CONF: orig %.4f  v2 %.4f  v3a %.4f'%(crps_v3(qo,te),crps_v3(qe,te),b3))
cols=['ols32','dall','dl','d3','d6','d12','lev','lev5','acc']
def fit_corr(cols,groups,alpha,R_):
    corr=np.zeros((len(F),6))
    for g in np.unique(groups):
        gm=groups==g
        for j,h in enumerate(hh):
            X=np.stack([F[c].values*h for c in cols],1); m=tr&gm
            if m.sum()<50: continue
            mdl=Ridge(alpha=alpha,fit_intercept=False).fit(X[m],R_[m,j],sample_weight=sg[m]/sg[m].mean()); corr[gm,j]=mdl.predict(X[gm])
    return corr
for name,groups in [('pooled',np.zeros(len(F),int)),('vol q5',qcut(vol,5)),('L bins',np.digitize(F.L.values,[13.5,20.5,32.5,40.5,64.5])),('dn q5',qcut(dnv,5))]:
    c_=fit_corr(cols,groups,3.0,R3); sc=crps_v3(q3+(c_*sg[:,None])[:,:,None],te)
    print('%-8s post-hoc linear corr on v3a: CONF %.4f (%.1f%%)'%(name,sc,100*(sc/b3-1)))
# bias check: median residual by sign of dall (is there asymmetry left?)
print('v3a: share median below actual %.3f ; by sign(dall): up-trend %.3f, down-trend %.3f'%((ye>med3).mean(),(ye>med3)[F.dall.values>0].mean(),(ye>med3)[F.dall.values<0].mean()))
print('mean residual (sigma) h=6: up-trend windows %.2f, down-trend windows %.2f'%(np.median(R3[F.dall.values>0,5]),np.median(R3[F.dall.values<0,5])))
```