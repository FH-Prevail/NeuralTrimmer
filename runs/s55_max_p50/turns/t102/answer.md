The v2 construction is confirmed: ff0 row 984 = +ρ_c, row 316 = −ρ_c, ff1 columns carry ±κ·rms_ref·δ_nat/post_ff_ln.scale, and ρ_c is orthogonal to the mean input. The natural MLP-19 output RMS varies a lot across windows (CV 0.33), and post_ff_ln divides by it, so a fixed ω gives a window-dependent effective gain. Before spending forward passes on more internals, I'll check on the data I already have how decode quality grows with training size (fit on EXPL windows, test on CONF windows from fwd_2 and fwd_7), and whether the log-RMS of the natural MLP output is decodable. That tells me how many more windows I need.

```python
import numpy as np, json
from sklearn.linear_model import Ridge
# combine fwd_2 and fwd_7 windows (dedupe by (id,origin))
meta7=json.load(open('/work/fwd_7/meta.json')); ids7=np.array(meta7['item_id']).astype(str); org7=np.array(meta7['origin']).astype(int)
R19_7=np.load('/work/fwd_7/resid_19.npy').astype(np.float64); A19_7=np.load('/work/fwd_7/attn_out_19.npy').astype(np.float64)
a7=R19_7+A19_7; xn7=a7/np.sqrt((a7**2).mean(-1,keepdims=True)+1e-6)*sc_ff
q7=np.load('/work/fwd_7/forecast_q.npy'); y7=np.load('/work/fwd_7/y.npy')
key2={(i,k) for i,k in zip(ids2,org2)}; keep7=np.array([(i,k) not in key2 for i,k in zip(ids7,org7)])
ctx7=[hist[i][:len(hist[i])-k] for i,k in zip(ids7,org7)]
F7=pd.DataFrame([feats(c) for c in ctx7]); F7['split']=[split_map[i] for i in ids7]
last7=np.array([c[-1] for c in ctx7]); O6_7=(q7[:,5,4]-last7)/F7.sig.values
XN=np.concatenate([xn2,xn7[keep7]],0); FF=pd.concat([F2,F7[keep7]],ignore_index=True); OO6=np.concatenate([O6,O6_7[keep7]])
print('combined windows',len(FF),'EXPL',(FF.split=='EXPL').sum(),'CONF',(FF.split=='CONF').sum())
isE=(FF.split=='EXPL').values; isC=~isE
tgt={'dall6':6*FF.dall.values,'O6':OO6,'needed(1.4)':1.4*6*FF.dall.values-OO6}
def fit_eval(Xtr,ytr,Xte,yte,alpha):
    X=np.concatenate([Xtr[:,0],Xtr[:,1]],0); y=np.concatenate([ytr,-ytr],0)
    m=Ridge(alpha=alpha,fit_intercept=False).fit(X,y); p=(m.predict(Xte[:,0])-m.predict(Xte[:,1]))/2
    return 1-((yte-p)**2).sum()/((yte-yte.mean())**2).sum()
idxE=np.where(isE)[0]; rng=np.random.default_rng(0)
rows=[]
for nE in [500,1000,2000,len(idxE)]:
    sel=rng.permutation(idxE)[:nE]
    for tname,t in tgt.items():
        best=max((fit_eval(XN[sel],t[sel],XN[isC],t[isC],al),al) for al in [3,10,30,100])
        rows.append((nE,tname,round(best[0],3),best[1]))
print(pd.DataFrame(rows,columns=['n_EXPL_train','target','R2 on CONF','alpha']).pivot(index='n_EXPL_train',columns='target',values='R2 on CONF'))
```