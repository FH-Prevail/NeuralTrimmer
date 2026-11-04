A per-volatility-bin linear correction would gain a further 3.9% CRPS over v2 on CONF. In the high-volatility bins, the fitted extra correction is about +1.0 × h × dall, meaning the edited model still barely extrapolates the whole-context slope there. I'll quantify this directly: for each volatility bin and context-length bin, how much of the whole-context drift the original model, v2 and the actual values extrapolate over 6 steps.

```python
import numpy as np, pandas as pd
last=np.array([c[-1] for c in ctxs]); sg=F.sig.values
def ext(q):   # 6-step median change from last value, sigma units
    return (q[:,5,4]-last)/sg
chg_o=ext(qo); chg_e=ext(qe); chg_a=(ye[:,5]-last)/sg
dl6=6*F.dall.values; ol6=6*F.ols32.values
def frac(chg,ref,m):  # LS fraction of reference drift extrapolated
    return (chg[m]*ref[m]).sum()/(ref[m]**2).sum()
rows=[]
for name,col,bins in [('vol','vol',[0,.107,.193,.342,.613,2]),('L','L',[0,13,17,20,24,32,48,300])]:
    b=pd.cut(F[col],bins,labels=False)
    for k in range(len(bins)-1):
        m=(b==k).values
        rows.append(dict(by=name,bin='%g-%g'%(bins[k],bins[k+1]),n=m.sum(),
                         dall_orig=frac(chg_o,dl6,m),dall_v2=frac(chg_e,dl6,m),dall_act=frac(chg_a,dl6,m),
                         ols_orig=frac(chg_o,ol6,m),ols_v2=frac(chg_e,ol6,m),ols_act=frac(chg_a,ol6,m),
                         rms_dall6=np.sqrt((dl6[m]**2).mean()),rms_ols6=np.sqrt((ol6[m]**2).mean())))
print(pd.DataFrame(rows).round(2).to_string())
print('corr(dall,ols32)=%.3f ; corr by vol bin:'%np.corrcoef(F.dall,F.ols32)[0,1],[round(np.corrcoef(F.dall[F.volbin==k],F.ols32[F.volbin==k])[0,1],2) for k in range(5)])
```