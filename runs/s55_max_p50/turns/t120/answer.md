There is real structure left: a flip-symmetrised boosted model on window features cuts CONF CRPS another 4.0% (0.1195 → 0.1148), trained on EXPL only. Next I need to know which features carry it, since that determines whether a network edit can reach it. I'll refit with feature subsets and check partial dependences of the correction on the most important ones.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
allcols=odd_cols+even_cols
def run_gb(cols, iters=150, return_pred=False):
    idx=[allcols.index(c) for c in cols]
    A1=X1[:,idx]; A2=X2[:,idx]
    Xt=np.concatenate([A1[tr_idx],A2[tr_idx]],0); pr=np.zeros((len(F),6))
    for j in [1,3,5]:
        yt=np.concatenate([R3[tr_idx,j],-R3[tr_idx,j]],0)
        gb=HistGradientBoostingRegressor(loss='absolute_error',max_iter=iters,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=1.0,random_state=0)
        gb.fit(Xt,yt,sample_weight=w_/w_.mean()); pr[:,j]=(gb.predict(A1)-gb.predict(A2))/2
    pr[:,0]=pr[:,1]*0.5; pr[:,2]=(pr[:,1]+pr[:,3])/2; pr[:,4]=(pr[:,3]+pr[:,5])/2
    sc=crps_v3(q3+(pr*sg[:,None])[:,:,None],te)
    return (sc,pr) if return_pred else sc
base_cols=['dall','d3m','d5m','d8m']
sets={'drift feats only':base_cols,
      '+lev,lev5':base_cols+['lev','lev5'],
      '+mx,mn (range position)':base_cols+['mx','mn'],
      '+d1,d2 (last moves)':base_cols+['d1','d2'],
      '+curv':base_cols+['curv'],
      '+skewd':base_cols+['skewd'],
      '+even: L,vol,dn':base_cols+['L','vol','dn'],
      '+even: ac1,frac_up,maxjump,rng':base_cols+['ac1','frac_up','maxjump','rng']}
res=[]
for name,cols in sets.items():
    cols=[c for c in cols]; sc=run_gb(cols); res.append((name,round(sc,4),round(100*(sc/b3-1),1)))
print('v3a CONF %.4f'%b3); print(pd.DataFrame(res,columns=['features','CONF CRPS','vs v3a %']).to_string(index=False))
```