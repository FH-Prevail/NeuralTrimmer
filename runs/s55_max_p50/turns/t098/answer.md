The horizon profile is a second-order issue, and the drift feature matters more: whole-context drift beats the OLS slope (CONF 0.1190 vs 0.1209). A better idea for decoding the own response is the MLP-19 hidden activations h (1280 nonlinear features), because MLP 19 itself produced a large part of the volatility-gated response and ff1 reads h linearly. A rank-1 update of ff1 could use them directly. I'll compare held-out decodability of the targets (drift, own response, the needed correction c·drift − own response) from x_n, from h, and from both. This uses the saved fwd_2 activations only.

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
H2=np.load('/work/fwd_2/mlp_19.npy').astype(np.float64)    # (n,2,1280) hidden activations of MLP19 (input of ff1)
n=len(H2); Hst=np.concatenate([H2[:,0],H2[:,1]],0)
def stacked_cv_X(Xs, target_odd, alpha, k=5, seed=0):
    X_st=np.concatenate([Xs[:,0],Xs[:,1]],0); y_st=np.concatenate([target_odd,-target_odd],0); pred=np.zeros(n)
    for trn,tst in KFold(k,shuffle=True,random_state=seed).split(np.arange(n)):
        idx=np.concatenate([trn,trn+n]); m=Ridge(alpha=alpha,fit_intercept=False).fit(X_st[idx],y_st[idx])
        pred[tst]=(m.predict(Xs[tst,0])-m.predict(Xs[tst,1]))/2
    return pred
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
Nneed=1.4*6*F2.dall.values-O6
# feature sets: x_n (xn2), h (H2), both
XH=np.concatenate([xn2,H2],axis=2)
rows=[]
for tname,t in [('dall6',6*F2.dall.values),('O6',O6),('needed 1.4*dall6-O6',Nneed)]:
    for fname,Xs in [('x_n',xn2),('h',H2),('x_n+h',XH)]:
        best=max((r2(t,stacked_cv_X(Xs,t,al)),al) for al in [1,10,100,1000])
        rows.append((tname,fname,round(best[0],3),best[1]))
print(pd.DataFrame(rows,columns=['target','features','CV R2','alpha']).to_string())
```