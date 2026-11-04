The v2 gain is concentrated in regular, monotone trends (−17% MASE) and nearly absent for irregular or high-volatility windows (−1% to −3%). Those windows carry the highest CRPS (0.18–0.20). I'll test whether a window-type-specific linear correction, fit separately per volatility and regularity bin, shows a real signal there, because the single pooled linear correction might be hiding it.

```python
import numpy as np
cols_all=['ols32','dall','dl','d3','d6','d12','lev','lev5']
def fit_apply_masked(cols, tr_mask, alpha, groups):
    corr=np.zeros((len(F),6))
    for gval in np.unique(groups):
        gm=(groups==gval)
        for j,h in enumerate(hh):
            X=design(F,cols,h); w=F.sig.values
            trm=tr_mask&gm
            m=Ridge(alpha=alpha,fit_intercept=False).fit(X[trm],R[trm,j],sample_weight=w[trm]/w[trm].mean())
            corr[gm,j]=m.predict(X[gm])
    return corr
base_te=crps_tot(qe,te)
print('baseline CONF v2 %.4f'%base_te)
for gname,groups in [('volbin',F.volbin.values),('dnbin',pd.cut(F.dn,[-.01,.3,.6,.9,1.01],labels=False).values),
                     ('vol x dn',(F.volbin.values>=3).astype(int)*10+pd.cut(F.dn,[-.01,.3,.6,.9,1.01],labels=False).values)]:
    corr=fit_apply_masked(cols_all,tr,3.0,groups)
    sc=crps_tot(qe+(corr*F.sig.values[:,None])[:,:,None],te)
    print(gname,'CONF CRPS %.4f (%.1f%% vs v2)'%(sc,100*(sc/base_te-1)))
# which coefficient patterns? for the high-vol bin (volbin 4), show fitted coefficient at h=3 and h=6
for b in [0,2,4]:
    m=tr&(F.volbin.values==b)
    out=[]
    for j in [2,5]:
        X=design(F,cols_all,hh[j]); w=F.sig.values
        mdl=Ridge(alpha=3.0,fit_intercept=False).fit(X[m],R[m,j],sample_weight=w[m]/w[m].mean())
        out.append(dict(zip(cols_all,(mdl.coef_*hh[j]).round(2))))   # coef * h = effective response of residual at that horizon per feature unit
    print('volbin',b,'h=3',out[0]); print('        h=6',out[1])
```