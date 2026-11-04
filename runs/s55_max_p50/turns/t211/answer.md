Sim results on CONF (L≥13), reweighted to the origin-0 length mix (crps0):

| Setup | crps0 vs original |
|---|---|
| v3b-1 decode | -14.85% (the sim underestimates the real fwd_11 gain by about 1.7 pts: actual -16.76% vs sim -15.04%) |
| Exact-feature oracle, odd15 | -16.4% |
| Exact-feature oracle, old24 | -16.57% |
| Exact-feature oracle, old24 + new6 | -16.74% |
| Exact-feature oracle, old24 + new6, **weighted by context σ** | **-17.3%** |

Two takeaways:
- Decode noise costs about 1.7 pts versus the oracle.
- Weighting the level-2 fit by σ (the actual CRPS weight) gains about 0.6 pt, with MASE unchanged.

To stay clearly inside the "analysis, not training" rule, I'll use closed-form ridge everywhere from here on instead of the iterative Huber solver. Now the level-1 study:

- Train a stacked-flip ridge decoder of all 30 exact features from `[x_n, h]` on 5-fold item-grouped EXPL data.
- Compare "old data only" (fwd_8/9) against "all EXPL" (about 1.7× more) on held-out CONF R².
- Pick the ridge strength per feature.

```python
import numpy as np, pandas as pd, torch, time
torch.set_num_threads(8)
t0=time.time()
Xm=np.load('/work/X_v4.npy',mmap_mode='r')
cols30=old24+new6
Tall=F[cols30].values.astype(np.float64); Tall=np.nan_to_num(Tall)
expl_all=np.where(valid&W.expl.values)[0]; conf=np.where(valid&~W.expl.values)[0]
item_codes=pd.factorize(W.item)[0]
rng=np.random.RandomState(0); itm_fold=rng.randint(0,5,item_codes.max()+1)
fold=itm_fold[item_codes]
mu_col=np.asarray(Xm[expl_all[:4000]]).mean((0,1)).astype(np.float32)   # centering vector
nus=[1e-3,3e-3,1e-2,3e-2,1e-1,3e-1]
def gram(idx, wt):
    A=torch.from_numpy(np.concatenate([np.asarray(Xm[idx,0])-mu_col,np.asarray(Xm[idx,1])-mu_col],0))
    ww=torch.from_numpy(np.concatenate([wt,wt]).astype(np.float32))
    T=torch.from_numpy(np.concatenate([Tall[idx],-Tall[idx]],0).astype(np.float32))
    Aw=A*ww[:,None]
    return (Aw.T@A).double(), (Aw.T@T).double(), float(ww.sum())
def solve_all(G,B,N):
    e,V=torch.linalg.eigh(G); VtB=V.T@B; tr=float(e.sum())/G.shape[0]
    return {nu: (V@(VtB/(e[:,None]+nu*tr))) for nu in nus}
def decode_pred(idx,beta):   # flip-averaged odd decode
    out=np.zeros((len(idx),beta.shape[1]))
    for a in range(0,len(idx),3000):
        ii=idx[a:a+3000]; xa=torch.from_numpy(np.asarray(Xm[ii,0])-mu_col).double(); xb=torch.from_numpy(np.asarray(Xm[ii,1])-mu_col).double()
        out[a:a+len(ii)]=((xa@beta-xb@beta)/2).numpy()
    return out
def r2(pred,idx): 
    t=Tall[idx]; return 1-((t-pred)**2).sum(0)/((t-t.mean(0))**2).sum(0)
def study(train_idx, tag, wt_fn=lambda idx: np.ones(len(idx))):
    # OOF over folds within train_idx, then full-train model on CONF
    oof={nu:np.zeros((len(train_idx),len(cols30))) for nu in nus}
    Gs={}
    for k in range(5):
        te=np.where(fold[train_idx]==k)[0]; tr_=np.where(fold[train_idx]!=k)[0]
        Gs[k]=gram(train_idx[te],wt_fn(train_idx[te]))
    Gt=sum(Gs[k][0] for k in range(5)); Bt=sum(Gs[k][1] for k in range(5)); Nt=sum(Gs[k][2] for k in range(5))
    for k in range(5):
        te=np.where(fold[train_idx]==k)[0]
        bet=solve_all(Gt-Gs[k][0],Bt-Gs[k][1],Nt-Gs[k][2])
        for nu in nus: oof[nu][te]=decode_pred(train_idx[te],bet[nu])
    full=solve_all(Gt,Bt,Nt)
    conf_pred={nu:decode_pred(conf,full[nu]) for nu in nus}
    print(tag,'n_train',len(train_idx),'elapsed',round(time.time()-t0),'s')
    key=['dall6','O6','s10','s32','d1','O1','lev','dall6*vol','O6*vol']
    print('  R2 CONF by nu (rows) for',key)
    for nu in nus:
        r=r2(conf_pred[nu],conf); print('  nu=%g'%nu,[round(r[cols30.index(c)],3) for c in key])
    return oof,conf_pred,full
src=W.src.values
train_old=expl_all[np.isin(src[expl_all],(8,9))]
res_old=study(train_old,'OLD-DATA (fwd_8,9)')
res_all=study(expl_all,'ALL-EXPL')
import pickle; pickle.dump({'cols30':cols30,'expl_all':expl_all,'conf':conf},open('/work/idx_v4.pkl','wb'))
```