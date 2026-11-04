Tighter winsorization helps: clipping s* at the 5th/95th percentile gives exact-feature crps0 −16.7%, versus −16.3% at 0.5/99.5. Weighting by σ·length-bin is about neutral for crps0 and slightly lowers MASE on the raw mix. Now the same on the real decoded features, using the all-EXPL decoder: the winsor level, the ridge strength λ2 and the weighting, plus a per-length-bin breakdown for the best variant so I can see where decode noise still costs.

```python
import numpy as np
wl=wlen_all
def l2_decoded(res, nu, clip, wmode, lam2, train_idx):
    oof=res[0][nu]; cf=res[1][nu]; scl=oof.std(0)+1e-9
    lo_,hi_=np.percentile(sstar[train_idx],clip); tgt=np.clip(sstar[train_idx],lo_,hi_)
    w={'sd':sw_sd[train_idx],'sd*len':sw_sd[train_idx]*wl[train_idx],'none':None}[wmode]
    fl=fold[train_idx]; s_oof=np.zeros(len(train_idx))
    for k in range(5):
        te=fl==k; c=l2_fit(oof[~te],tgt[~te],None if w is None else w[~te],lam2,scl); s_oof[te]=(oof[te]/scl)@c
    c=l2_fit(oof,tgt,w,lam2,scl); s_cf=(cf/scl)@c
    return s_oof,s_cf,c,scl
b_tr=score(np.zeros(len(expl_all)),expl_all)
print('%-9s %-7s %-6s | EXPL-OOF crps0 mase0 | CONF crps0 mase0 crps mase'%('clip','w','lam2'))
best=None
for clip in ((5,95),(2,98),(10,90)):
    for wmode in ('sd','sd*len'):
        for lam2 in (3e-3,1e-2,3e-2):
            s_oof,s_cf,c,scl=l2_decoded(res_all,0.01,clip,wmode,lam2,expl_all)
            a=rel(score(s_oof,expl_all),b_tr); b=rel(score(s_cf,conf),b0)
            print('%-9s %-7s %-6g | %7.2f %7.2f | %7.2f %7.2f %7.2f %7.2f'%(str(clip),wmode,lam2,a['crps0'],a['mase0'],b['crps0'],b['mase0'],b['crps'],b['mase']))
            if best is None or a['crps0']+a['mase0']<best[0]: best=(a['crps0']+a['mase0'],clip,wmode,lam2,s_cf)
print('best by EXPL-OOF:',best[1:4])
s_cf=best[4]
ql0,m0=sim_losses(np.zeros(len(conf)),conf); ql1,m1=sim_losses(s_cf,conf); Lc=W.L.values[conf]
print('per-length-bin CONF change (candidate vs orig): bin, n, CRPS%%, MASE%%')
for lo,hi in ((13,21),(21,33),(33,41),(41,49),(49,61),(61,81),(81,10**6)):
    m=(Lc>=lo)&(Lc<hi); 
    if m.sum()>0: print('  [%d,%d) n=%4d  CRPS %6.1f  MASE %6.1f'%(lo,hi,m.sum(),100*(ql1[m].sum()/ql0[m].sum()-1),100*(m1[m].mean()/m0[m].mean()-1)))
# v3b-1 per-bin for reference
ql2,m2=sim_losses(sv[conf],conf)
print('v3b-1 decode-sim per bin:')
for lo,hi in ((13,21),(21,33),(33,41),(41,49),(49,61),(61,81),(81,10**6)):
    m=(Lc>=lo)&(Lc<hi)
    if m.sum()>0: print('  [%d,%d) CRPS %6.1f MASE %6.1f'%(lo,hi,100*(ql2[m].sum()/ql0[m].sum()-1),100*(m2[m].mean()/m0[m].mean()-1)))
```