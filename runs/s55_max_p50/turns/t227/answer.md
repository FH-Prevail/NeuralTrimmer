The results are clear:
- **Feedback features are essential.** Dropping the model's own-forecast features (O) costs 2.4 pts of crps0, and the O3/O1 variants hardly matter.
- **Distillation wins.** Decoding the exact-feature oracle shift directly as one target (E2 oracle, ridge ν=0.03, no extra calibration) beats the two-level fit: crps0 −14.84% vs −14.44% and mase0 −16.69% vs −16.19%. It is also simpler, with a single linear readout.
- **Calibration should stay at k=1.** Re-scaling by the MSE slope (k≈1.09) is clearly worse for CRPS.

I'll look at how robust that is before building. I'll check the dose-response of the distilled readout by origin on CONF (is strength 1.0 right for origins 6–7, and is anything better than 1 for the later ones?), the decode R² for the oracle target, and a larger ridge grid.

```python
import numpy as np
j=cols30_ext=None
cols_ext=cols_bak+list(Tor.keys()); jE2=cols_ext.index('TorcE2')
ogc=W.origin.values[conf]; ogx=W.origin.values[expl_all]
print('decode R2 of TorcE2 on CONF per nu:',{nu: round(float(1-((Tor['TorcE2'][conf]-res_ext[1][nu][:,jE2])**2).sum()/((Tor['TorcE2'][conf]-Tor['TorcE2'][conf].mean())**2).sum()),3) for nu in (3e-3,1e-2,3e-2)})
s_d=res_ext[1][3e-2][:,jE2]
print('dose-response of distilled TorcE2 (nu=.03) on CONF: crps0 / mase0 change (%) by multiplier')
for lam in (0.6,0.8,0.9,1.0,1.1,1.2,1.4):
    r=rel(score(lam*s_d,conf),b0); 
    r67=rel(score(lam*s_d[ogc<=7],conf[ogc<=7]),score(np.zeros((ogc<=7).sum()),conf[ogc<=7]))
    r89=rel(score(lam*s_d[ogc>=8],conf[ogc>=8]),score(np.zeros((ogc>=8).sum()),conf[ogc>=8]))
    print('  lam=%.1f  all: %6.2f %6.2f | origins 6-7: %6.2f %6.2f | origins 8-9: %6.2f %6.2f'%(lam,r['crps0'],r['mase0'],r67['crps0'],r67['mase0'],r89['crps0'],r89['mase0']))
# bigger nu grid for the oracle target only (single-target ridge, reuse solve machinery)
def single_target_decode(col, nus_=(0.03,0.1,0.3)):
    out={}
    Gs=[gram_cache[k] for k in range(5)] if 'gram_cache' in globals() else None
    return out
# stacking: oracle decode + 30 decoded features (level-2 ridge on OOF)
nu=3e-2; oofA=np.concatenate([res_ext[0][nu][:,[jE2]],res_ext[0][nu][:,:30]],1); cfA=np.concatenate([res_ext[1][nu][:,[jE2]],res_ext[1][nu][:,:30]],1)
scl=oofA.std(0)+1e-9; lo_,hi_=np.percentile(sstar[expl_all],(5,95)); t=np.clip(sstar[expl_all],lo_,hi_)
for lam2 in (1e-2,1e-1,1.0):
    c=l2_fit(oofA,t,sw_sd[expl_all],lam2,scl); show('stack(oracle+30) lam2=%g'%lam2,(cfA/scl)@c)
# per-length-bin for distilled vs 2-level
ql0,m0=sim_losses(np.zeros(len(conf)),conf); ql1,m1=sim_losses(s_d,conf); ql2,m2=sim_losses(sv[conf],conf); Lc=W.L.values[conf]
print('per-bin CONF CRPS%/MASE%: distilled E2 | v3b-1')
for lo,hi in ((13,21),(21,33),(33,41),(41,49),(49,61),(61,81),(81,10**6)):
    m=(Lc>=lo)&(Lc<hi); print('  [%3d,%4d) n=%5d  %6.1f %6.1f | %6.1f %6.1f'%(lo,min(hi,999),m.sum(),100*(ql1[m].sum()/ql0[m].sum()-1),100*(m1[m].mean()/m0[m].mean()-1),100*(ql2[m].sum()/ql0[m].sum()-1),100*(m2[m].mean()/m0[m].mean()-1)))
```