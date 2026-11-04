The targeted gating helps where it should. On L 61–100 the CRPS goes from 0.0674 (24 targets) to 0.0630 with g4 (original: 0.0620), and on L 101–300 from 0.0720 to 0.0689 (original: 0.0657). Short bins are unchanged and overall MASE goes from 3.3135 to 3.3002. The long-context harm is mostly removed; what remains is decode noise.

Before investing in new output patterns for a rank-2 design, I'll re-measure its simulated headroom on this better setup (H + g4 features, natural weights, CRPS and MASE) by fitting each horizon separately against the fixed-profile fit.

```python
# Headroom of per-horizon (free profile) shifts vs fixed profile, on H+g4 decoded features (natural-mix weights, CRPS & MASE)
S_o_fix, S_c_fix, cfix, Wf_fix = res_g['H + g4 (36)']
o_g, c_g, _ = decode_general(sets_g['H + g4 (36)'])
tgt_hL = (Y_L - fq_L[:,:,4])/sdL1[:,None]
def sim_free(idx, Sh, w):
    q = fq_L[idx] + (Sh*sdL1[idx][:,None])[:,:,None]
    ql=crps_w(q,Y_L[idx]); ms=mase_w(q,idx)
    return (w*ql).sum()/(w*np.abs(Y_L[idx]).sum(axis=1)).sum(), (w*ms).sum()/w.sum()
S_ex_h=np.zeros((len(ex2),6)); S_cf_h=np.zeros((len(cf2),6)); coef_h=[]
for hh in range(6):
    yv = tgt_hL[ex2][:,hh]
    for tr,tt in GroupKFold(n_splits=5).split(ex2, groups=grp2[ex2]):
        c_=fit_l2w(o_g[tr], yv[tr], w_ex[tr], 0.1); S_ex_h[tt,hh]=o_g[tt]@c_
    c_=fit_l2w(o_g, yv, w_ex, 0.1); S_cf_h[:,hh]=c_g@c_; coef_h.append(c_)
coef_h=np.array(coef_h).T       # (36,6)
print('fixed profile: EXPL', [round(v,4) for v in sim_w(ex2,S_o_fix,w_ex)], 'CONF', [round(v,4) for v in sim_w(cf2,S_c_fix,w_cf)])
print('free per-h   : EXPL', [round(v,4) for v in sim_free(ex2,S_ex_h,w_ex)], 'CONF', [round(v,4) for v in sim_free(cf2,S_cf_h,w_cf)])
# rank truncations using weighted SVD of the per-h shift matrix (EXPL)
Uw,sw,Vw = np.linalg.svd(S_ex_h*np.sqrt(w_ex)[:,None], full_matrices=False)
print('sing values', sw.round(1)); print('profiles'); print(Vw[:3].round(3))
for r in [1,2,3]:
    P_r = Vw[:r].T@Vw[:r]
    print(f'rank {r}: EXPL', [round(v,4) for v in sim_free(ex2,S_ex_h@P_r,w_ex)], 'CONF', [round(v,4) for v in sim_free(cf2,S_cf_h@P_r,w_cf)])
```