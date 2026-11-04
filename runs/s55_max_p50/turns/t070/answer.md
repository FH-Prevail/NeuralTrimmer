The natural-pattern injection at κ = 0.5 gives CRPS −10.1% and MASE −11.2% on the paired windows, with every category improved (−6% to −12%) and every length bucket except the 84 windows with more than 80 values. Median bias shrank from −2.8 to −2.0 scale units, and the tool's slope ratio went from 0.24 to 0.55. This is the first edit with a clear mechanism and a large effect. I'll back it up, update the notes, and then check offline, on EXPL windows only, whether the realized profile now matches the design (≈ 0.5·h per unit slope), and how the gain splits by length and trend consistency. That decides the next dose.

```python
import shutil, numpy as np, pandas as pd
shutil.copytree('/work/edited','/work/best_1', dirs_exist_ok=True)
with open('/work/notes.md','a') as f:
    f.write("""
## Progress (conversation 2)
- Probe (fwd_4): clean ramps/exp growth/zigzag-ramps are extrapolated ~perfectly (slope ratio .92-1.06) at all n>=8 -> damping is NOT inherent; it is selective: real random-walk-like (irregular) trends are treated as mean-reverting noise. By dn=dall/scale: monotone(dn>.98) model ratio .96 vs noisy(.35-.9) -.2..+.5; actual ratio ~1.7-1.8 in both.
- Lag regression: model's response to last diff is NEGATIVE (-0.18) (reverts last move); actual +0.5..0.7 (momentum). Sum-of-lag response to uniform drift: model .43 vs actual 3.0 (h=6, sigma units).
- Attribution along readout beta (ridge of C6 on resid_20, R2 .85 heldout), per unit slope, clean vs noisy up-trends: tok -2.05 both; M0 .78/-.05, M1 .62/-.74, M2 .36/-.01, M3 .70/.14, M18 .88/.29, M19 1.78/.29, A19 -.55/-.01, A18 -.15/.30; totals clean 2.89 vs noisy -1.15. => gating by trend regularity lives mostly in MLPs 0-3 and 18-19.
- Slope (OLS slope of last<=32 values in sigma units) is linearly decodable from RMS-normalised resid at every layer (R2 .99 at L0, .89 heldout at L19).
- Post-hoc oracle: f + 0.75*h*olsslope gives EXPL CRPS .1385->.1221, MASE 3.83->3.34.
- EDIT v1 (L19 neuron pair 984/316 overwritten: ff0 rows +-rho (slope decode), ff1 cols +-omega, min-norm omega from C-readouts): CRPS -2.6%, MASE -3.0%. Realized profile (-1,-.3,0,.5,.9,1.5) != designed (.75..4.5): mistake = used C_h readouts (change from last) not Z_h, and min-norm direction leaves natural subspace.
- EDIT v2 (same neurons; omega = kappa*rms_ref*delta_nat/s19, delta_nat = natural-variation (PCA K=60) pattern for dZ_h = h per unit slope with last-value feature fixed; kappa=.5): fwd_6 sample(9000,seed1) origins 6,7: CRPS -10.1%, MASE -11.2% (all categories improve; >80 ctx slightly worse n=84). Saved as /work/best_1. ingredients in /work/ingredients_v2.npz.
- silu(z)-silu(-z)=z => neuron pair is an exactly linear path; neurons 984,316 are ~dead (importance 300x below median).
""")
# offline analysis of fwd_6 (EXPL only)
W6, ctx6, Y6, Qo6, Qe6 = load_pair(6)
E6 = ~W6.conf.values; sc6 = W6.scale.values; ok6 = E6 & (sc6>0)
print('EXPL windows', ok6.sum(), ' original', np.round(score(Y6,Qo6,sc6,E6),4), ' edited', np.round(score(Y6,Qe6,sc6,E6),4))
dm6 = Qe6[:,:,4]-Qo6[:,:,4]
sdv = np.where(W6.sd.values>0, W6.sd.values, np.inf)
osl6 = W6.osl_raw.values
# realized response in sigma units per unit OLS slope (sigma units) by horizon
resp = [ (dm6[ok6,h]/sdv[ok6]*osl6[ok6]/sdv[ok6]).sum()/((osl6[ok6]/sdv[ok6])**2).sum() for h in range(6)]
print('realized dZ_h per unit slope (sigma): ', np.round(resp,2), ' designed 0.5*h =', [0.5*h for h in range(1,7)])
x6 = np.arange(1,7)[None,:]*osl6[:,None]
kap6 = lambda m: (x6[m].ravel()*dm6[m].ravel()).sum()/(x6[m].ravel()**2).sum()
for a,b in [(0,13),(14,20),(21,32),(33,64),(65,300)]:
    mk = ok6 & (W6.L.values>=a)&(W6.L.values<=b)
    print('L',(a,b), mk.sum(), 'kappa_eff', round(kap6(mk),3), ' CRPS/MASE orig', np.round(score(Y6,Qo6,sc6,mk),4), ' edited', np.round(score(Y6,Qe6,sc6,mk),4))
dn6 = W6.dall.values/np.where(sc6>0,sc6,1)
for lo,hi in [(-1.01,-0.9),(-0.9,-0.35),(-0.35,0.35),(0.35,0.7),(0.7,0.98),(0.98,1.01)]:
    mk = ok6 & (dn6>=lo)&(dn6<hi)
    print('dn',(lo,hi), mk.sum(), 'kappa_eff', round(kap6(mk),3), ' CRPS orig/edited', np.round(score(Y6,Qo6,sc6,mk)[0],4), np.round(score(Y6,Qe6,sc6,mk)[0],4))
```