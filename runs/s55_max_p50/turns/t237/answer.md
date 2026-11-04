Label-informed distillation is the first real step up. Ridge-decoding 0.6·oracle + 0.4·(clipped realized-optimal shift) lifts the CONF sim from crps0 −15.2% / mase0 −16.8% to −16.1% / −17.9%, which is better than the exact-feature oracle itself. The decoder can pick up predictive structure in the activations that my hand-built features miss. Weighting the ridge by σ doesn't help.

The mixing weight clearly isn't optimal at 0.4, but a pure label fit is noisy, so ridge strength and mixing have to be chosen together. I'll scan mixing α ∈ {0.4, 0.6, 0.8, 1.0} against ridge strength ν ∈ {0.03, 0.1, 0.3, 1}, with output multipliers (a shrunk decode needs a larger one). Selection uses the EXPL out-of-fold score only; CONF is printed for confirmation.

```python
import numpy as np, time
t0=time.time()
alphas=[0.0,0.4,0.6,0.8,1.0]
Tm=np.stack([(1-a)*T_e2+a*s_cl for a in alphas],1)
nus_grid=(3e-2,1e-1,3e-1,1.0)
r_m=study2(expl_all,Tm,nus_=nus_grid)
print('elapsed',round(time.time()-t0),'s')
b_tr=score(np.zeros(len(expl_all)),expl_all)
print('%-6s %-5s %-5s | EXPL-OOF crps0 mase0 | CONF crps0 mase0 raw_crps raw_mase | R2(T_orc) CONF'%('alpha','nu','mult'))
rows=[]
for ai,a in enumerate(alphas):
    for nu in nus_grid:
        for m in (0.9,1.0,1.2,1.5):
            so=m*r_m[0][nu][:,ai]; sc_=m*r_m[1][nu][:,ai]
            ro=rel(score(so,expl_all),b_tr); rc=rel(score(sc_,conf),b0)
            rows.append((a,nu,m,ro['crps0'],ro['mase0'],rc['crps0'],rc['mase0'],rc['crps'],rc['mase']))
R=pd.DataFrame(rows,columns=['alpha','nu','mult','oof_crps0','oof_mase0','cf_crps0','cf_mase0','cf_crps','cf_mase'])
# best multiplier per (alpha,nu) by EXPL-OOF crps0+mase0
best=R.loc[R.groupby(['alpha','nu']).apply(lambda d:(d.oof_crps0+d.oof_mase0).idxmin())]
print(best.round(2).to_string(index=False))
```