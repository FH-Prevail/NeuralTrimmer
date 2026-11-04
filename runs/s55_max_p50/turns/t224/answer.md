That failed on a stale global, not on the method: the weights dictionary in `l2_decoded` still pointed at the old, shorter length-weight array `wl`. Resetting it and rerunning the same comparison.

```python
import numpy as np
wl=wlen_all
cands={}
for nu in (3e-3,1e-2):
    for lam2 in (3e-3,1e-2,3e-2):
        s_oof,s_cf,c,scl=l2_decoded(res_all,nu,(5,95),'sd',lam2,expl_all)
        a=rel(score(s_oof,expl_all),score(np.zeros(len(expl_all)),expl_all))
        r=show('nu=%g lam2=%g (EXPL-OOF crps0 %.2f)'%(nu,lam2,a['crps0']),s_cf); cands[(nu,lam2)]=(s_oof,s_cf,c,scl)
s_oof,s_cf,c,scl=cands[(3e-3,1e-2)]
ql0,m0=sim_losses(np.zeros(len(conf)),conf); ql1,m1=sim_losses(s_cf,conf); ql2,m2=sim_losses(sv[conf],conf); Lc=W.L.values[conf]; ogc=W.origin.values[conf]
print('per-length-bin CONF: new vs v3b-1 (CRPS%, MASE%)')
for lo,hi in ((13,21),(21,33),(33,41),(41,49),(49,61),(61,81),(81,10**6)):
    m=(Lc>=lo)&(Lc<hi)
    print('  [%3d,%4d) n=%5d  new: %6.1f %6.1f | v3b-1: %6.1f %6.1f'%(lo,min(hi,999),m.sum(),100*(ql1[m].sum()/ql0[m].sum()-1),100*(m1[m].mean()/m0[m].mean()-1),100*(ql2[m].sum()/ql0[m].sum()-1),100*(m2[m].mean()/m0[m].mean()-1)))
print('by origin CONF (new CRPS%, v3b-1 CRPS%):',{o:(round(100*(ql1[ogc==o].sum()/ql0[ogc==o].sum()-1),1),round(100*(ql2[ogc==o].sum()/ql0[ogc==o].sum()-1),1)) for o in (6,7,8,9)})
print('level-2 coefficients (std-scaled), nu=.003 lam2=.01:'); print({cols30[i]:round(c[i],3) for i in np.argsort(-np.abs(c))[:12]})
```