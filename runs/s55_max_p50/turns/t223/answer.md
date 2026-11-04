More data helped, with diminishing returns: held-out CONF R² for dall6 goes 0.910 → 0.918, O6 0.902 → 0.908, s10 0.939 → 0.945 as the training set grows 1.45×. Now level 2 on the new decoder, compared with the v3b-1 decode sim recomputed on the new, larger CONF set (12,958 windows), with a per-length-bin breakdown.

```python
import numpy as np
# v3b-1 decode-sim on all new windows
vec=np.concatenate([np.load('/work/ingredients_v3b1.npz')['rho_x'],np.load('/work/ingredients_v3b1.npz')['beta_full']]).astype(np.float32)
s_old=np.zeros(len(W))
for a in range(0,len(W),2000):
    blk=np.asarray(Xm[a:a+2000])@vec; s_old[a:a+2000]=(blk[:,0]-blk[:,1])/2
sv=0.819*s_old+0.057
def show(tag,s_cf,idx=None):
    idx=conf if idx is None else idx; b=score(np.zeros(len(idx)),idx); r=rel(score(s_cf,idx),b)
    print('%-34s crps0 %6.2f mase0 %6.2f | raw crps %6.2f mase %6.2f'%(tag,r['crps0'],r['mase0'],r['crps'],r['mase'])); return r
show('v3b-1 decode-sim (CONF new)',sv[conf])
cands={}
for nu in (3e-3,1e-2):
    for lam2 in (3e-3,1e-2,3e-2):
        s_oof,s_cf,c,scl=l2_decoded(res_all,nu,(5,95),'sd',lam2,expl_all)
        a=rel(score(s_oof,expl_all),score(np.zeros(len(expl_all)),expl_all))
        r=show('nu=%g lam2=%g (EXPL-OOF crps0 %.2f)'%(nu,lam2,a['crps0']),s_cf); cands[(nu,lam2)]=(s_oof,s_cf,c,scl)
# per-bin for nu=.003, lam2=.01
s_oof,s_cf,c,scl=cands[(3e-3,1e-2)]
ql0,m0=sim_losses(np.zeros(len(conf)),conf); ql1,m1=sim_losses(s_cf,conf); ql2,m2=sim_losses(sv[conf],conf); Lc=W.L.values[conf]; ogc=W.origin.values[conf]
print('per-length-bin CONF: new vs v3b-1 (CRPS%, MASE%)')
for lo,hi in ((13,21),(21,33),(33,41),(41,49),(49,61),(61,81),(81,10**6)):
    m=(Lc>=lo)&(Lc<hi)
    print('  [%3d,%4d) n=%5d  new: %6.1f %6.1f | v3b-1: %6.1f %6.1f'%(lo,min(hi,999),m.sum(),100*(ql1[m].sum()/ql0[m].sum()-1),100*(m1[m].mean()/m0[m].mean()-1),100*(ql2[m].sum()/ql0[m].sum()-1),100*(m2[m].mean()/m0[m].mean()-1)))
print('by origin CONF (new CRPS%, v3b-1 CRPS%):',{o:(round(100*(ql1[ogc==o].sum()/ql0[ogc==o].sum()-1),1),round(100*(ql2[ogc==o].sum()/ql0[ogc==o].sum()-1),1)) for o in (6,7,8,9)})
print('level-2 coefficients (std-scaled) for nu=.003 lam2=.01:'); print({cols30[i]:round(c[i],3) for i in np.argsort(-np.abs(c))[:12]})
```