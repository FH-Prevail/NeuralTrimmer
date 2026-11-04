Gating the drift extrapolation by volatility would give about −4.3% more CRPS than v2 on CONF (vol quintiles × whole-context drift), and nothing else I tried comes close. A volatility-gated correction is a product of an even feature and an odd feature, so I need to know how well the relevant quantities can be read linearly from the layer-19 MLP input. I'll rebuild that input from the saved fwd_2 activations (resid_19 + attn_out_19, RMS-normalised). Then I'll test held-out linear decodability of: whole-context drift, volatility, the model's own 6-step response, and the "needed correction".

```python
import numpy as np, pandas as pd, json
from sklearn.linear_model import Ridge
meta2=json.load(open('/work/fwd_2/meta.json')); ids2=np.array(meta2['item_id']).astype(str); org2=np.array(meta2['origin']).astype(int)
R19=np.load('/work/fwd_2/resid_19.npy').astype(np.float64); A19=np.load('/work/fwd_2/attn_out_19.npy').astype(np.float64)
sc_ff=load_original('stacked_xf.19.pre_ff_ln.scale').numpy().astype(np.float64)
a2=R19+A19                                           # (n,2,1280) input of pre_ff_ln (pass 0 = x, pass 1 = -x)
xn2=a2/np.sqrt((a2**2).mean(-1,keepdims=True)+1e-6)*sc_ff   # MLP19 input
ctx2=[hist[i][:len(hist[i])-k] for i,k in zip(ids2,org2)]
F2=pd.DataFrame([feats(c) for c in ctx2]); F2['split']=[split_map[i] for i in ids2]
q2=np.load('/work/fwd_2/forecast_q.npy'); y2=np.load('/work/fwd_2/y.npy')
sg2=F2.sig.values; last2=np.array([c[-1] for c in ctx2])
O6=(q2[:,5,4]-last2)/sg2; T6=(y2[:,5]-last2)/sg2
print('fwd_2 windows',len(F2),'EXPL',(F2.split=='EXPL').sum(),'L>32',(F2.L>32).sum(), 'corr(dall, O6)=%.2f'%np.corrcoef(F2.dall,O6)[0,1])
# odd component of the MLP input: (xn(x) - xn(-x))/2 ; even component: (xn(x)+xn(-x))/2
xo=(xn2[:,0]-xn2[:,1])/2; xe=(xn2[:,0]+xn2[:,1])/2
from sklearn.model_selection import KFold
def cv_r2(X,y,alpha,k=5,seed=0):
    pred=np.zeros(len(y))
    for trn,tst in KFold(k,shuffle=True,random_state=seed).split(X):
        m=Ridge(alpha=alpha).fit(X[trn],y[trn]); pred[tst]=m.predict(X[tst])
    return 1-((y-pred)**2).sum()/((y-y.mean())**2).sum(), pred
tg={'dall*6':6*F2.dall.values,'ols32*6':6*F2.ols32.values,'O6 (own change)':O6,'T6 (actual change)':T6,'needed T6-O6':T6-O6,'vol':F2.vol.values,'log vol':np.log(F2.vol.values+1e-3)}
for name,y in tg.items():
    for feat,X in [('odd',xo),('even',xe)]:
        if (name in ('vol','log vol'))!=(feat=='even'): continue
        best=max((cv_r2(X,y,al)[0],al) for al in [1,10,100,1000])
        print('%-20s from %-4s part: CV R2 %.3f (alpha %g)'%(name,feat,best[0],best[1]))
```