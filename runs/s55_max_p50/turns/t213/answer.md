The all-EXPL decoder with σ-weighted level 2 reaches CONF crps0 −15.5% and mase0 −16.2%. That is better than the v3b-1 decode sim (−14.85% / −14.34%), and the long-context windows now also improve (raw CRPS −10.1% vs −8.4%, raw MASE −9.0% vs −4.0%). It sits about 0.8 pt below the exact-feature closed-form reference (−16.3%).

One more anomaly: the closed-form exact-feature fit (−16.3%) is worse than the earlier Huber fit (−17.3%), so robustness of the level-2 target matters. CRPS is an L1-type loss, so the target should look like a conditional median, not a mean. I'll stay closed-form and test tighter winsorization of s*, combined with σ weights and origin-0 length weights, first in the exact-feature setting where it is cheap.

```python
import numpy as np
print('s* percentiles (EXPL):',np.percentile(sstar[expl_all],[0.5,2,5,10,25,50,75,90,95,98,99.5]).round(2))
wlen_all=wts(np.arange(len(W)))   # length-bin weights toward origin-0 mix (computed on all windows)
Fex=np.nan_to_num(F[cols].values); scl_ex=Fex[expl_all].std(0)
def exact_run(clip, wmode, lam2=1e-2):
    lo_,hi_=np.percentile(sstar[expl_all],clip) if isinstance(clip,tuple) else (-clip,clip)
    tgt=np.clip(sstar,lo_,hi_)
    if wmode=='sd': w=sw_sd[expl_all]
    elif wmode=='sd*len': w=sw_sd[expl_all]*wlen_all[expl_all]
    elif wmode=='sqrtsd*len': w=np.sqrt(sw_sd[expl_all])*wlen_all[expl_all]
    else: w=None
    c=l2_fit(Fex[expl_all],tgt[expl_all],w,lam2,scl_ex); sh=(Fex[conf]/scl_ex)@c
    return rel(score(sh,conf),b0)
print('%-14s %-12s %8s %8s %8s %8s'%('clip','weights','crps0','mase0','crps','mase'))
for clip in ((0.5,99.5),(2,98),(5,95),(10,90),(20,80),3.0,1.5):
    for wmode in ('sd','sd*len','sqrtsd*len'):
        r=exact_run(clip,wmode); print('%-14s %-12s %8.2f %8.2f %8.2f %8.2f'%(str(clip),wmode,r['crps0'],r['mase0'],r['crps'],r['mase']))
```