The regression-based model of the head explains most of what happened, apart from a scale factor. Read through the actual head outputs Z_h, the saved direction was predicted to give a response of (−0.7, 0.4, 1.4, 2.5, 3.6, 4.9) per unit slope. That has the same shape as the realized (−1.0, −0.3, 0.0, 0.5, 0.9, 1.5), which confirms the error. My design targeted the change from the last value, while the heads output Z_h, and the min-norm direction also moved the network's internal last-value feature by −1.8 per unit slope, which pushed forecast levels down. The realized magnitude is about a third of predicted, which is typical when a direction leaves the natural variation of the residual stream, where regression and the true head response disagree. The robust fix is to build the write direction from the natural co-variation: the pattern of residual changes that accompanies forecast changes with the last-value feature held fixed. As a check on feasibility, I'll look at the post-norm scale vectors of the last sublayers, because a write through a post-norm can only reach dimensions where that scale is not tiny.

```python
import numpy as np
for nm in ['stacked_xf.19.post_ff_ln.scale','stacked_xf.19.post_attn_ln.scale','stacked_xf.18.post_ff_ln.scale','stacked_xf.18.post_attn_ln.scale','stacked_xf.17.post_ff_ln.scale']:
    sv = load_original(nm).numpy().astype(np.float64)
    print(nm, 'mean|s| %.3f  median %.3f  frac<0.05 %.3f  frac<0.15 %.3f  max %.2f'%(np.abs(sv).mean(), np.median(np.abs(sv)), (np.abs(sv)<0.05).mean(), (np.abs(sv)<0.15).mean(), np.abs(sv).max()))
# natural-variation pattern in a PCA subspace of r_20 (EXPL, both passes)
R20 = Lr[20].astype(np.float64)
Xall = R20[ex_all].reshape(-1,1280); mu_r = Xall.mean(0)
U_,S_,Vt_ = np.linalg.svd(Xall-mu_r, full_matrices=False)
ev = S_**2/np.sum(S_**2)
print('PCs for 90/99/99.9% variance:', [int(np.searchsorted(np.cumsum(ev),p))+1 for p in (.9,.99,.999)])
K=60
V = Vt_[:K].T                                   # (1280,K)
scores = (Xall-mu_r)@V                           # (n,K)
# targets (odd symmetric): Z_1..Z_6 and last_norm; pass0 +, pass1 -
tg = np.stack([Zh[ex_all][:,h] for h in range(6)]+[lastn2[ex_all]],1)         # (nw,7)
Tg = np.stack([tg,-tg],1).reshape(-1,7)
Tm = Tg.mean(0)
# regress targets on PC scores (OLS in PC space)
Bpc,*_ = np.linalg.lstsq(scores, Tg-Tm, rcond=None)      # (K,7)
pred = scores@Bpc+Tm
print('R2 of 7 targets from K=%d PCs:'%K, [round(r2(Tg[:,k],pred[:,k]),3) for k in range(7)])
Sig = np.cov(scores.T)                                  # (K,K)
kappa_t = 1.0
t_vec = np.array(list(kappa_t*np.arange(1,7))+[0.0])    # change Z_h by h per unit slope, keep last-value feature fixed
Bp = Bpc.T                                              # (7,K)  readouts in PC space
dpc = Sig@Bp.T@np.linalg.solve(Bp@Sig@Bp.T, t_vec)      # natural-pattern displacement in PC space
delta_nat = V@dpc                                       # (1280,) change of r_20 per unit slope (kappa=1)
print('check readout of delta_nat (should be 1..6, 0):', (Bp@dpc).round(3))
print('|delta_nat|', np.linalg.norm(delta_nat).round(3), ' vs |delta1 (kappa .75)|', np.linalg.norm(delta1).round(3), ' cos(delta_nat, delta1)', (delta_nat@delta1/np.linalg.norm(delta_nat)/np.linalg.norm(delta1)).round(3))
s19a = np.abs(s19)
for lo,hi in [(0,0.05),(0.05,0.15),(0.15,0.5),(0.5,10)]:
    m_ = (s19a>=lo)&(s19a<hi); print('s19 in',(lo,hi),'dims',m_.sum(),' share of |delta_nat|^2: %.3f'%((delta_nat[m_]**2).sum()/(delta_nat**2).sum()))
```