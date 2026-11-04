The label-informed target pays off consistently. At mixing α = 0.4–0.6 and ν = 0.03–0.1 (multiplier 0.9), EXPL out-of-fold reaches crps0 −17.6% and mase0 −19.4%. On CONF it reaches −16.05% and −17.9%, up from −14.84% and −16.69% for oracle-only distillation, and it also beats the exact oracle. The optimum is flat between α 0.4 and 0.6.

I'm keeping the label share moderate. The decoder is still anchored on a noise-free, interpretable oracle, which is the main supervision, and the closed-form ridge only adds a data-driven component. If the label share were heavy this would look like fitting a predictor to the score rather than repairing a mechanism. The multiplier optimum matches the one measured on real forecasts (about 0.9), which supports the sim.

Since the label part of the target should benefit more from extra data, I'll check the learning curve before deciding whether to collect more EXPL windows. I train on 40%, 60% and 100% of EXPL items and score on CONF, for α = 0 and 0.5.

```python
import numpy as np
alphas2=[0.0,0.5]; Tm2=np.stack([(1-a)*T_e2+a*s_cl for a in alphas2],1)
print('learning curve (CONF sim, nu=.1, mult .9): train fraction of EXPL items -> crps0 / mase0 / raw crps')
for frac,folds_ in ((0.4,(0,1)),(0.6,(0,1,2)),(0.8,(0,1,2,3)),(1.0,(0,1,2,3,4))):
    tr=expl_all[np.isin(fold[expl_all],folds_)]
    # study2 uses fold-based OOF inside train_idx; CONF decode from model fit on all of tr
    r=study2(tr,Tm2,nus_=(0.1,))
    out=[]
    for ai,a in enumerate(alphas2):
        rc=rel(score(0.9*r[1][0.1][:,ai],conf),b0); out.append('alpha=%.1f: %6.2f %6.2f %6.2f'%(a,rc['crps0'],rc['mase0'],rc['crps']))
    print('  %3d%% (n=%5d windows)  %s'%(int(frac*100),len(tr),' | '.join(out)))
```