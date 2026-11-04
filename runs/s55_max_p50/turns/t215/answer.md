The candidate pipeline (all-EXPL decoder, ν=0.01; level 2 with s* clipped at the 5th/95th percentile, σ weights, λ2=0.003) reaches CONF crps0 −16.0% and mase0 −16.5%. That is +1.2 pts and +2.2 pts over the v3b-1 decode sim, and every length bin improves (the >60 bins, about 1.4% of origin-0 series, remain harmful at +8–10%).

An important caveat from the earlier time-slice study: the optimal shift strength falls with origin (about 1.0 at origin 6, 0.5–0.75 at origins 8–13), and my level-2 fit mixes origins 6–22. Origin 0, the real evaluation, is closer in time to origin 6. I'll measure the optimal strength by origin for this candidate on its EXPL out-of-fold predictions, to decide how to weight origins in the final fit.

```python
import numpy as np
s_oof,s_cf,c_best,scl_best=l2_decoded(res_all,0.01,(5,95),'sd',0.003,expl_all)
og=W.origin.values
lams=np.round(np.arange(0,2.01,0.2),2)
print('EXPL-OOF: optimal strength multiplier by origin (CRPS-sim), and gain at lam=1 / at best')
for lab,sel in (('6',og[expl_all]==6),('7',og[expl_all]==7),('8',og[expl_all]==8),('9',og[expl_all]==9),('10-22',og[expl_all]>=10),('6-7',og[expl_all]<=7)):
    idx=expl_all[sel]; s=s_oof[sel]; 
    # origin-0 length-reweighting inside
    res_=[]
    for lam in lams:
        ql,ms=sim_losses(lam*s,idx); w=wts(idx); res_.append(((w*ql).sum()/(w*absy[idx]).sum(), ms.mean()))
    cr=np.array([r[0] for r in res_]); ma=np.array([r[1] for r in res_])
    print('origin %-5s n=%5d  lam_opt(crps0)=%.1f lam_opt(mase)=%.1f | crps0 gain lam=1: %.1f%%  best: %.1f%% | mase gain lam=1 %.1f%%'%(lab,len(idx),lams[cr.argmin()],lams[ma.argmin()],100*(cr[5]/cr[0]-1),100*(cr.min()/cr[0]-1),100*(ma[5]/ma[0]-1)))
# distribution of origins in EXPL train set
print(pd.Series(og[expl_all]).value_counts().sort_index().to_dict())
# mean realized-optimal ratio: regress sstar on s_oof by origin (slope ~ calibration)
for lab,sel in (('6-7',og[expl_all]<=7),('8-9',(og[expl_all]>=8)&(og[expl_all]<=9)),('10+',og[expl_all]>=10)):
    t=np.clip(sstar[expl_all][sel],-4,4); x=s_oof[sel]; print('origin',lab,'slope of clipped s* on s_oof: %.2f'%((x*t).sum()/(x*x).sum()))
```