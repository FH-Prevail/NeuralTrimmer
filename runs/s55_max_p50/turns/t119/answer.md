Post-hoc linear corrections on top of v3a no longer help on CONF (they get 0.6–1.1% worse), so no linear structure in the slope and level features is left to repair. A positive bias remains (actual above the median in 58% of windows, +0.24σ for up-trends and +0.49σ for down-trends). But flip invariance exactly cancels any even shift, so that part is out of reach. To see whether any nonlinear structure is still reachable, I'll fit a flip-symmetrised gradient-boosting model on a richer feature set, as a diagnostic only. It is trained on EXPL, scored on CONF, and tells me if it is worth hunting for more.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
def rich_feats(c):
    c=np.asarray(c,float); L=len(c); s=c.std(); s=1.0 if s<1e-6 else s; u=(c-c.mean())/s; d=np.diff(u)
    def drift(k): k=min(k,L-1); return (u[-1]-u[-1-k])/k
    ad=np.abs(d).mean()+1e-9
    # odd features
    odd=dict(d1=d[-1],d2=d[-2] if L>2 else 0,d3m=d[-3:].mean(),d5m=drift(5),d8m=drift(8),dall=drift(L-1),lev=u[-1],lev5=u[-1]-u[-5:].mean(),
             curv=(drift(3)-drift(8)) , mx=(u.max()-u[-1]), mn=(u[-1]-u.min()), skewd=np.mean(d**3)/(ad**3))
    even=dict(L=L,vol=d.std(),dn=abs(u[-1]-u[0])/((L-1)*ad),ac1=np.corrcoef(d[:-1],d[1:])[0,1] if len(d)>3 and d.std()>0 else 0,rng=u.max()-u.min(),
              frac_up=(d>0).mean(),maxjump=np.abs(d).max()/ad)
    return odd,even
RF=[rich_feats(c) for c in ctxs]
odd_cols=list(RF[0][0].keys()); even_cols=list(RF[0][1].keys())
Xodd=np.array([[r[0][k] for k in odd_cols] for r in RF]); Xev=np.array([[r[1][k] for k in even_cols] for r in RF])
X1=np.concatenate([Xodd,Xev],1); X2=np.concatenate([-Xodd,Xev],1)           # flipped windows (skew flips sign too; fine)
tr_idx=np.where(tr)[0]
Xtr_=np.concatenate([X1[tr_idx],X2[tr_idx]],0); w_=np.concatenate([sg[tr_idx],sg[tr_idx]],0)
pred_all=np.zeros((len(F),6))
for j,h in [(1,2),(3,4),(5,6)]:
    ytr_=np.concatenate([R3[tr_idx,j],-R3[tr_idx,j]],0)
    gb=HistGradientBoostingRegressor(loss='absolute_error',max_iter=150,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=1.0,random_state=0)
    gb.fit(Xtr_,ytr_,sample_weight=w_/w_.mean())
    pred_all[:,j]=(gb.predict(X1)-gb.predict(X2))/2                     # odd part
pred_all[:,0]=pred_all[:,1]*0.5; pred_all[:,2]=(pred_all[:,1]+pred_all[:,3])/2; pred_all[:,4]=(pred_all[:,3]+pred_all[:,5])/2
sc=crps_v3(q3+(pred_all*sg[:,None])[:,:,None],te)
print('GB (flip-symmetrised, L1) correction on v3a residuals: CONF %.4f vs v3a %.4f (%.1f%%)'%(sc,b3,100*(sc/b3-1)))
imp=pd.Series(np.abs(pred_all[te,5]),index=None).describe(); print('mean |GB correction h=6| (sigma) on CONF: %.3f'%np.abs(pred_all[te,5]).mean())
```