The two-profile oracle with exact features gains only +0.8 pt in crps0, since the second component is a weak predictor (corr 0.35). With decode noise, and given how the earlier multi-pair attempt failed, I estimate under +0.4 pt realizable, so I'm dropping that idea.

One more ceiling check before settling. How much does fully flexible gating (a gradient-boosted oracle on exact features, symmetrized to be exactly odd) add over my gated-linear E2 oracle? If it is under about 1 pt, nonlinearity is exhausted and I stop exploring it. This is analysis of the achievable ceiling, not an edit.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
odd_c=['dall6','s5','s10','s32','curv6','d1','d2','d3','last5','lev','mnmx','fu','O6','O3','O1']; ev_c=['vol','lnLc','mad','dn','hL']
Z=np.nan_to_num(F[odd_c+ev_c].values)
lo_,hi_=np.percentile(S12[expl_all,0],(5,95)); tg1=np.clip(S12[:,0],lo_,hi_)
def aug(idx):
    Zi=Z[idx].copy(); Zf=Zi.copy(); Zf[:,:len(odd_c)]*=-1
    return np.concatenate([Zi,Zf],0), np.concatenate([tg1[idx],-tg1[idx]]), np.concatenate([sw_sd[idx],sw_sd[idx]])
Xa,ya,wa=aug(expl_all)
res_gb={}
for depth,iters in ((3,200),(5,300)):
    gb=HistGradientBoostingRegressor(max_depth=depth,max_iter=iters,learning_rate=0.05,min_samples_leaf=150,l2_regularization=5.0,random_state=0).fit(Xa,ya,sample_weight=wa)
    Zc=Z[conf]; Zf=Zc.copy(); Zf[:,:len(odd_c)]*=-1
    s_g=(gb.predict(Zc)-gb.predict(Zf))/2
    for m in (0.9,1.0):
        r=r2_(sim2(m*s_g,0*s_g,conf)); print('GBM exact oracle depth=%d iters=%d mult=%.1f:'%(depth,iters,m),{k:r[k] for k in ('crps0','mase0','crps','mase')})
    res_gb[depth]=s_g
print('reference: E2 exact oracle (s1) crps0 -15.87 mase0 -18.21')
# linear-in-GBM-prediction + E2 oracle blend potential
s_e2=fits['s1'][conf]
for a_ in (0.5,):
    r=r2_(sim2(a_*res_gb[5]+(1-a_)*s_e2,0*s_e2,conf)); print('blend 50/50 GBM5 & E2:',{k:r[k] for k in ('crps0','mase0')})
```