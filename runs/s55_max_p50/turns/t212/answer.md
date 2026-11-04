More training data helps measurably. Held-out CONF R² for the key decoded features moves like this:

| Feature | Old data (fwd_8/9) | All EXPL |
|---|---|---|
| whole-context drift (dall6) | 0.888 | 0.910 |
| model's own 6-step change (O6) | 0.890 | 0.902 |
| 10-step slope | 0.917 | 0.939 |

Now level 2, in closed form. I fit a weighted ridge of the best per-window shift s* on the out-of-fold decoded features (standardized, s* winsorized at the 0.5/99.5 percentiles). Ridge strength is chosen on EXPL out-of-fold CRPS only, then scored once on CONF. I compare the old-data decoder against the all-EXPL decoder, unweighted against σ-weighted, and an exact-feature reference.

```python
import numpy as np, pandas as pd
cols=cols30; pos={c:i for i,c in enumerate(cols)}
sw_sd=np.clip(sd/np.median(sd[expl_all]),0.2,5.0)
lo_,hi_=np.percentile(sstar[expl_all],[0.5,99.5]); sst_w=np.clip(sstar,lo_,hi_)
def l2_fit(Fd, tgt, w, lam2, scl):
    A=Fd/scl; ww=np.ones(len(A)) if w is None else w
    G=(A*ww[:,None]).T@A+lam2*ww.sum()*np.eye(A.shape[1]); return np.linalg.solve(G,(A*ww[:,None]).T@tgt)
def l2_eval(res, nu, wmode, lam2, train_idx, tag=''):
    oof=res[0][nu]; cf=res[1][nu]; scl=oof.std(0)+1e-9
    w=None if wmode=='none' else sw_sd[train_idx]**wmode
    # nested OOF on train
    fl=fold[train_idx]; s_oof=np.zeros(len(train_idx))
    for k in range(5):
        te=fl==k; c=l2_fit(oof[~te],sst_w[train_idx][~te],None if w is None else w[~te],lam2,scl); s_oof[te]=(oof[te]/scl)@c
    c=l2_fit(oof,sst_w[train_idx],w,lam2,scl); s_conf=(cf/scl)@c
    b_tr=score(np.zeros(len(train_idx)),train_idx); b_cf=score(np.zeros(len(conf)),conf)
    r_tr=rel(score(s_oof,train_idx),b_tr); r_cf=rel(score(s_conf,conf),b_cf)
    return r_tr,r_cf,c,scl
print('v3b-1 decode-sim CONF ref: crps0 -14.85 mase0 -14.34 | exact-feature oracle (huber, sd-wt) crps0 -17.3')
for tag,res,tr_idx,nu in (('OLD-data',res_old,train_old,0.03),('ALL-EXPL',res_all,expl_all,0.01)):
    for wmode in ('none',1.0):
        for lam2 in (1e-3,1e-2,1e-1):
            r_tr,r_cf,_,_=l2_eval(res,nu,wmode,lam2,tr_idx)
            print('%-9s w=%-4s lam2=%-6g | train-OOF crps0 %6.2f mase0 %6.2f | CONF crps0 %6.2f crps %6.2f mase0 %6.2f mase %6.2f'%(tag,str(wmode),lam2,r_tr['crps0'],r_tr['mase0'],r_cf['crps0'],r_cf['crps'],r_cf['mase0'],r_cf['mase']))
# exact-feature reference with the same closed-form level 2 (no decode noise)
Fex=F[cols].values; Fex=np.nan_to_num(Fex); scl=Fex[expl_all].std(0)
for wmode in ('none',1.0):
    w=None if wmode=='none' else sw_sd[expl_all]**wmode
    c=l2_fit(Fex[expl_all],sst_w[expl_all],w,1e-2,scl); s_c=(Fex[conf]/scl)@c
    print('EXACT feats closed-form w=%s: CONF'%wmode, rel(score(s_c,conf),b0))
```