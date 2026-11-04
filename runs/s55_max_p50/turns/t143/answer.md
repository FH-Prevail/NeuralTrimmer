With the h-readout, the all-features gated set (H) gets simulated CRPS 0.1117 on EXPL (out-of-fold) and 0.1116 on CONF, about 2% below the v3a-style baseline (0.1142 / 0.1139). Structurally it costs nothing extra: it is the same single scalar written along the same output pattern, with a decode over both `x_n` (pair neurons) and `h` (rank-1 `ff1` update).

Before building it I want to check two design choices on the same simulation. Is my fixed (h/6)·γ_h shift profile limiting? I'll fit each horizon separately and compare. And does the readout need the dead-pair neurons at all, or does `h` alone read about as well?

```python
# (1) per-horizon free fit vs fixed profile; (2) h-only decode vs x+h
ci_H=[tnames.index(c) for c in tnames]
tgt_h = (Yd - fq[:,:,4])/sd_d[:,None]          # (n,6) residual per horizon in sigma units
def sim_crps_free(idx, Sh):                     # Sh: (n,6) shifts in sigma units
    q = fq[idx] + (Sh*sd_d[idx][:,None])[:,:,None]
    return crps_w(q, Yd[idx]).sum()/np.abs(Yd[idx]).sum()
S_ex = np.zeros((len(ex_idx),6)); S_cfh=np.zeros((len(cf_idx),6))
for hh in range(6):
    yv = tgt_h[ex_idx][:,hh]
    for tr,tt in GroupKFold(n_splits=5).split(ex_idx, groups=grp_d[ex_idx]):
        coef,_=fit_l2(tnames, tr, oofH, yv); S_ex[tt,hh]=oofH[tt]@coef
    coef,_=fit_l2(tnames, np.arange(len(ex_idx)), oofH, yv); S_cfh[:,hh]=cfH@coef
print('per-h free fit (H feats): EXPL', round(sim_crps_free(ex_idx,S_ex),4), 'CONF', round(sim_crps_free(cf_idx,S_cfh),4), ' | fixed profile H: .1117/.1116')
# implied profile: ratio of fitted shift at h to h=6 (regression through origin)
print('implied shift profile S_h/S_6 (EXPL oof):', [round(float((S_ex[:,h]*S_ex[:,5]).sum()/(S_ex[:,5]**2).sum()),3) for h in range(6)], ' fixed prof:', prof.round(3))
# (2) h-only decode
def run_decode_h_only(lam_h=100.0):
    def stk(idx):
        Hh = np.concatenate([HN[idx,0,:][:,keep], HN[idx,1,:][:,keep]]).astype(np.float64)
        sc = np.concatenate([RMS[idx,0], RMS[idx,1]])/rms_ref; T0=Tm[idx]; T=np.concatenate([T0,-T0])*sc[:,None]
        return Hh,T,sc
    X,T,sc=stk(ex_idx); G=X.T@X; G[np.diag_indices_from(G)]+=lam_h; Wf=np.linalg.solve(G,X.T@T)
    Xa,_,_=stk(cf_idx); n_=len(cf_idx); pr=Xa@Wf; sct=np.concatenate([RMS[cf_idx,0],RMS[cf_idx,1]])/rms_ref; pr=pr/sct[:,None]
    return 0.5*(pr[:n_]-pr[n_:])
for lam_h in [30.0, 100.0, 300.0]:
    cfHo = run_decode_h_only(lam_h)
    print('h-only lam',lam_h,' R2 CONF dall6/s10/O6/O6*mad:', [round(r2(Tm[cf_idx,tnames.index(t)],cfHo[:,tnames.index(t)]),3) for t in ['dall6','s10','O6','O6*mad']])
```