The simulation is well calibrated: the v3a-style baseline gives CRPS 0.1142 (EXPL) and 0.1139 (CONF) against 0.1328/0.1332 unedited, a 14% gain that matches the realized −15%. The picture is sobering: with realistic (decoded) features, the richer combinations gain only 0.3–0.6% over v3a (more with the gated set, about −1.5%), far from the −4.5% exact-feature ceiling. Decode noise eats most of it.

The obvious lever is a better readout. One option costs nothing structurally: in the same MLP, a rank-1 update `ff1' = ff1 + omega ⊗ beta` adds `omega·(beta·h)`, a linear readout of the hidden neuron activations h, which are nonlinear features of x_n. Earlier I saw R² rise from 0.82 to 0.89 for O6 with h. I'll test that in the same simulation framework: ridge on [x_n, h] (2,560 features), with the pair neurons' own h excluded from the readout, out-of-fold on EXPL and fit-on-EXPL/test-on-CONF.

```python
# Does adding the MLP hidden activations h (readable via rank-1 ff1 update) improve decode and the simulated CRPS?
HN=[]
for k in [2,8,9]:
    d=P[k]; n=len(d['meta']['item_id'])
    for s in range(0,n,1024):
        HN.append(np.asarray(d['mlp_19'][s:s+1024]).astype(np.float32))
HN=np.concatenate(HN); print(HN.shape)
keep = np.ones(1280,bool); keep[[984,316]]=False
def stackXTH(idx, use_h=True):
    X = np.concatenate([XN[idx,0,:], XN[idx,1,:]]).astype(np.float64)
    if use_h:
        Hh = np.concatenate([HN[idx,0,:][:,keep], HN[idx,1,:][:,keep]]).astype(np.float64)
        X = np.concatenate([X, Hh], axis=1)
    sc = np.concatenate([RMS[idx,0], RMS[idx,1]])/rms_ref
    T0 = Tm[idx]; T = np.concatenate([T0, -T0])*sc[:,None]
    return X, T, sc
def run_decode(use_h, lam_x=100.0, lam_h=100.0):
    nf = 1280 + (1278 if use_h else 0)
    pen = np.concatenate([np.full(1280,lam_x), np.full(nf-1280, lam_h)])
    oof_ = np.zeros((len(ex_idx), len(tnames)))
    for tr,tt in GroupKFold(n_splits=5).split(ex_idx, groups=grp_d[ex_idx]):
        X,T,sc = stackXTH(ex_idx[tr], use_h); G=X.T@X; G[np.diag_indices_from(G)]+=pen; Wd=np.linalg.solve(G, X.T@T)
        Xa,_,_=stackXTH(ex_idx[tt], use_h); n_=len(tt)
        pr=Xa@Wd; sct=np.concatenate([RMS[ex_idx[tt],0],RMS[ex_idx[tt],1]])/rms_ref
        pr=pr/sct[:,None]
        oof_[tt]=0.5*(pr[:n_]-pr[n_:])
    X,T,sc = stackXTH(ex_idx, use_h); G=X.T@X; G[np.diag_indices_from(G)]+=pen; Wf=np.linalg.solve(G, X.T@T)
    Xa,_,_=stackXTH(cf_idx, use_h); n_=len(cf_idx)
    pr=Xa@Wf; sct=np.concatenate([RMS[cf_idx,0],RMS[cf_idx,1]])/rms_ref; pr=pr/sct[:,None]
    cf_=0.5*(pr[:n_]-pr[n_:])
    return oof_, cf_, Wf
t0=time.time()
oofH, cfH, WfH = run_decode(True, 100.0, 100.0)
print('time', round(time.time()-t0,1))
tabH = pd.DataFrame({'target':tnames,'R2_CONF_x':[r2(Tm[cf_idx,j],cfp[:,j]) for j in range(len(tnames))],'R2_CONF_x+h':[r2(Tm[cf_idx,j],cfH[:,j]) for j in range(len(tnames))],
                     'R2_oof_x':[r2(Tm[ex_idx,j],oof[:,j]) for j in range(len(tnames))],'R2_oof_x+h':[r2(Tm[ex_idx,j],oofH[:,j]) for j in range(len(tnames))]})
print(tabH.round(3).to_string())
```