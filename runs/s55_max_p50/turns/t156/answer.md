The exact-feature fits settle the design question. For L > 60 no combination beats the original: the best fit gives CRPS 0.0618 against 0.0620 for the original, and the fixed v3a blend is worse. So the right behavior there is to keep the original forecast, that is, shift ≈ 0. For 41–60, the per-bin fit (0.0814) is far better than the fixed blend (0.0905), and its mix differs: dall6 weight about 0.05 and s32 about 0.45, against 0.65–0.94 for short contexts. So the combination depends on context length, and a single global one is the weak point.

I'll make the decode target set length-gated: each base feature multiplied by one of five length gates (13–20, 21–32, 33–40, 41–60, >60), which gives 50 separately decoded targets. A level-2 Huber is then fit with natural length-mix weights, so rare long windows are weighted by their true frequency. The test is the simulated, decode-noise-aware CRPS and MASE on explore (out-of-fold) and confirm windows, overall and per length bin.

```python
# Length-gated decode targets (5 gates x 10 base feats) + level-2 Huber with natural-mix weights; sim CRPS/MASE overall and per bin
gates = {'g0':(13,20),'g1':(21,32),'g2':(33,40),'g3':(41,60),'g4':(61,10**6)}
base_f = ['O6','O3','dall6','s5','s10','s32','lev','mnmx','last5','d1']
def make_T(FDx, Lv_):
    cols={}
    for gname,(lo,hi) in gates.items():
        ind=((Lv_>=lo)&(Lv_<=hi)).astype(float)
        for b in base_f: cols[f'{b}@{gname}']=FDx[b].values*ind
    return pd.DataFrame(cols)
TG = make_T(FD_L, Lv); tn2 = list(TG.columns); Tm2 = TG.values
okL2 = Lv>=13
ex2 = np.where((D_L.split=='EXPL').values & okL2)[0]; cf2 = np.where((D_L.split=='CONF').values & okL2)[0]
grp2 = pd.factorize(D_L.item.values)[0]
# natural length-mix weights from fwd_10 (L>=13)
edges = [13,21,33,41,61,10**6]; binid = lambda L_: np.digitize(L_, edges)-1
nat = np.bincount(binid(Fd.L.values[okL]), minlength=5)/okL.sum()
def win_weights(idx):
    b_ = binid(Lv[idx]); samp = np.bincount(b_, minlength=5)/len(idx)
    return (nat/np.maximum(samp,1e-9))[b_]
def decode_general(Tmat, lam_x=100.0, lam_h=300.0, use_h=True):
    nf = 1280+(1278 if use_h else 0); pen=np.concatenate([np.full(1280,lam_x), np.full(nf-1280, lam_h)])
    def stk(idx):
        X = np.concatenate([XN_all[idx,0,:], XN_all[idx,1,:]]).astype(np.float64)
        if use_h: X = np.concatenate([X, np.concatenate([HN_all[idx,0,:][:,keep], HN_all[idx,1,:][:,keep]]).astype(np.float64)],axis=1)
        sc = np.concatenate([RMS_all[idx,0], RMS_all[idx,1]])/rms_ref
        T0=Tmat[idx]; return X, np.concatenate([T0,-T0])*sc[:,None], sc
    oof_=np.zeros((len(ex2),Tmat.shape[1]))
    for tr,tt in GroupKFold(n_splits=5).split(ex2, groups=grp2[ex2]):
        X,T,sc=stk(ex2[tr]); G=X.T@X; G[np.diag_indices_from(G)]+=pen; Wd=np.linalg.solve(G,X.T@T)
        Xa,_,sca=stk(ex2[tt]); n_=len(tt); pr=(Xa@Wd)/sca[:,None]; oof_[tt]=0.5*(pr[:n_]-pr[n_:])
    X,T,sc=stk(ex2); G=X.T@X; G[np.diag_indices_from(G)]+=pen; Wf=np.linalg.solve(G,X.T@T)
    Xa,_,sca=stk(cf2); n_=len(cf2); pr=(Xa@Wf)/sca[:,None]; cf_=0.5*(pr[:n_]-pr[n_:])
    return oof_, cf_, Wf
t0=time.time(); oof2, cf2p, Wf2 = decode_general(Tm2); print('decode time', round(time.time()-t0,1))
w_ex = win_weights(ex2); w_cf = win_weights(cf2)
def sim_w(idx, S6, w):
    shift=S6[:,None]*prof[None,:]*sdL1[idx][:,None]; q=fq_L[idx]+shift[:,:,None]
    ql=crps_w(q,Y_L[idx]); ms=mase_w(q,idx)
    return (w*ql).sum()/(w*np.abs(Y_L[idx]).sum(axis=1)).sum(), (w*ms).sum()/w.sum()
yex2 = tgt6_L[ex2]
def fit_l2w(X, y, w, alpha=1e-2, eps=1.35):
    s=X.std(0)+1e-9; hm=HuberRegressor(epsilon=eps, alpha=alpha, fit_intercept=False, max_iter=3000).fit(X/s, y, sample_weight=w); return hm.coef_/s
def l2_eval(oofM, cfM, alpha=1e-2):
    S_oof=np.zeros(len(ex2))
    for tr,tt in GroupKFold(n_splits=5).split(ex2, groups=grp2[ex2]):
        c_=fit_l2w(oofM[tr], yex2[tr], w_ex[tr], alpha); S_oof[tt]=oofM[tt]@c_
    c_=fit_l2w(oofM, yex2, w_ex, alpha); S_cf=cfM@c_
    return S_oof, S_cf, c_
c0e,m0e = sim_w(ex2, np.zeros(len(ex2)), w_ex); c0c,m0c = sim_w(cf2, np.zeros(len(cf2)), w_cf)
print(f'original (natural-mix weighted): EXPL CRPS {c0e:.4f} MASE {m0e:.3f} | CONF CRPS {c0c:.4f} MASE {m0c:.3f}')
for alpha in [1e-2, 1e-1, 1.0]:
    S_oof2, S_cf2, c2 = l2_eval(oof2, cf2p, alpha)
    ce,me = sim_w(ex2, S_oof2, w_ex); cc,mc = sim_w(cf2, S_cf2, w_cf)
    print(f'gated50 alpha={alpha}: EXPL CRPS {ce:.4f} MASE {me:.3f} | CONF CRPS {cc:.4f} MASE {mc:.3f}')
```