More windows from the same 2,048 items barely help (CONF R² for the needed-correction decode goes 0.825 → 0.830), because those 8,192 windows are correlated within items. Adding the MLP hidden activations gave a larger jump in the earlier cross-validation (0.836 → 0.885), so I'll test that again with the bigger training set. The pass-8/9 windows are the training set, and the CONF windows of fwd_2 (which have hidden activations) are the test set. I'll scan the relative penalty on the h block. This tells me whether an ff1 rank-1 update reading h is worth building on top of the x_n path.

```python
import numpy as np
from sklearn.linear_model import Ridge
H2c=H2[isC[:len(H2)]] if False else None
nF2=len(F2); isC2=(F2.split=='CONF').values
# test set: fwd_2 CONF windows (have h)
Xte_n=xn2[isC2]; Xte_h=H2[isC2]
tte={'dall6':6*F2.dall.values[isC2],'O6':O6[isC2],'needed(1.4)':(1.4*6*F2.dall.values-O6)[isC2]}
excl=[316,984]
mask_h=np.ones(1280,bool); mask_h[excl]=False
def stack_feats(xn,h,wh):
    return np.concatenate([xn,wh*h[...,mask_h]],axis=-1)
def fit_pred(Xtr,ytr,Xte,alpha):
    X=np.concatenate([Xtr[:,0],Xtr[:,1]],0); y=np.concatenate([ytr,-ytr],0)
    m=Ridge(alpha=alpha,fit_intercept=False).fit(X,y); return (m.predict(Xte[:,0])-m.predict(Xte[:,1]))/2, m
print('std of x_n coords %.3f, std of h coords %.3f'%(TR['xn'].std(),TR['h'].std()))
rows=[]
for tname in ['dall6','O6','needed(1.4)']:
    ytr=tT[tname]; yte=tte[tname]
    for wh in [0,0.5,1.0,2.0]:
        Xtr=stack_feats(TR['xn'],TR['h'],wh); Xte=stack_feats(Xte_n,Xte_h,wh)
        for al in [10,30,100]:
            p,_=fit_pred(Xtr,ytr,Xte,al); rows.append((tname,wh,al,1-((yte-p)**2).sum()/((yte-yte.mean())**2).sum()))
df=pd.DataFrame(rows,columns=['target','w_h','alpha','R2']); print(df.loc[df.groupby(['target','w_h']).R2.idxmax()].round(3).to_string(index=False))
```