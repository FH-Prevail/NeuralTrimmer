Calibration results:

- The v3b-1 median-shift profile over steps 1 to 6 is [0.13, 0.29, 0.47, 0.66, 0.83, 1.0] relative to step 6.
- All nine quantiles shift by the same amount, within 3%, so the fan is translated rigidly.
- Applying the old decoder vectors to recorded internals reproduces the realized shift on the 4,544 overlapping fwd_11 windows with correlation 0.93 (realized ≈ 0.82·s_old + 0.06).
- My MASE definition matches the tool exactly.

Next I set up the offline sim. It translates the original fan by profile·s·σ, with non-negativity applied. I score three things on CONF (L≥13), raw and reweighted to the origin-0 length distribution:

- the v3b-1 decode;
- exact-feature level-2 fits with different feature sets and weightings, to see how much headroom is left;
- a check that the sim reproduces the actual fwd_11 numbers on the overlapping windows.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import HuberRegressor
F=pd.read_pickle('/work/F_v4.pkl'); W=pd.read_pickle('/work/W_v4.pkl'); s_old=np.load('/work/s_old.npy')
qs=np.arange(1,10)/10; pi=np.array([0.132,0.291,0.467,0.663,0.832,1.0])
sd=F.sd.values; madraw=F.madraw.values; absy=np.abs(Y).sum(1)
valid=(~F.isna().any(axis=1).values)&(madraw>0)&(sd>0)
print('valid',valid.sum(),'of',len(valid))
def sim_losses(s, idx):
    q=Q[idx]+(pi[None,:]*s[:,None]*sd[idx,None])[:,:,None]; q=np.maximum(q,0)
    d=Y[idx][:,:,None]-q; ql=(2*np.abs(d*((d<=0)-qs))).mean(2).sum(1)
    mase=(np.abs(Y[idx]-q[:,:,4])/madraw[idx][:,None]).mean(1); return ql,mase
# origin-0 length distribution (practice histories) -> bin weights
bins=[13,21,33,41,49,61,81,10**6]
L0=PRACTICE.length.values; L0=L0[L0>=13]; p_eval=np.histogram(L0,bins)[0]/len(L0)
print('origin-0 length bin shares',dict(zip(['13-20','21-32','33-40','41-48','49-60','61-80','81+'],p_eval.round(3))))
Lw=W.L.values; binid=np.digitize(Lw,bins)-1
def wts(idx):
    pdat=np.bincount(binid[idx],minlength=7)/len(idx); return (p_eval/np.maximum(pdat,1e-9))[binid[idx]]
def score(s, idx):
    ql,ms=sim_losses(s,idx); w=wts(idx)
    return dict(crps=ql.sum()/absy[idx].sum(), crps0=(w*ql).sum()/(w*absy[idx]).sum(), mase=ms.mean(), mase0=(w*ms).sum()/w.sum())
conf=np.where(valid&~W.expl.values)[0]; expl=np.where(valid&W.expl.values)[0]
b0=score(np.zeros(len(conf)),conf); print('ORIGINAL on CONF',{k:round(v,4) for k,v in b0.items()})
def rel(sc,b): return {k:round(100*(sc[k]/b[k]-1),2) for k in sc}
sv=0.819*s_old+0.057
print('v3b-1 decode-sim CONF (% vs orig)',rel(score(sv[conf],conf),b0))
be=score(np.zeros(len(expl)),expl); print('v3b-1 decode-sim EXPL (in-sample for some)',rel(score(sv[expl],expl),be))
# sim vs actual on overlap with fwd_11 (check sim exactness)
fe=np.load('/work/fwd_11/forecast_edited.npz'); fo=np.load('/work/fwd_11/forecast_original.npz')
key11={(i,int(o)):k for k,(i,o) in enumerate(zip(fe['item_id'],fe['origin']))}
ov=np.array([r for r,(i,o) in enumerate(zip(W.item,W.origin)) if (i,int(o)) in key11 and valid[r]])
k11=np.array([key11[(W.item[r],int(W.origin[r]))] for r in ov])
act_e=fe['ql_sum'][k11].sum()/np.abs(fe['y'][k11]).sum(); act_o=fo['ql_sum'][k11].sum()/np.abs(fe['y'][k11]).sum()
ql_s,_=sim_losses(sv[ov],ov); print('overlap n',len(ov),'actual CRPS orig %.4f edited %.4f (%.2f%%) | sim edited %.4f (%.2f%%)'%(act_o,act_e,100*(act_e/act_o-1),ql_s.sum()/absy[ov].sum(),100*(ql_s.sum()/absy[ov].sum()/act_o-1)))
# exact-feature level-2 fits
rr=(Y-Q[:,:,4:5].squeeze(-1)*0)  # placeholder
res=(Y-Q[:,:,4])/sd[:,None]; sstar=(res*pi[None,:]).sum(1)/(pi**2).sum()
old24=['dall6','s5','s10','s32','curv6','d1','d2','d3','last5','lev','mnmx','O6','O3','O1','fu']+[f'{b}*{e}' for e in ('vol','lnLc','mad') for b in ('dall6','O6','s10')]
new6=[f'{b}*{e}' for e in ('hL','dn') for b in ('dall6','O6','s10')]
odd15=['dall6','s5','s10','s32','curv6','d1','d2','d3','last5','lev','mnmx','O6','O3','O1','fu']
def fit_eval(cols, weight=None, label=''):
    A=F[cols].values; s_=A[expl].std(0)+1e-9
    sw=None if weight is None else weight[expl]
    hr=HuberRegressor(epsilon=1.35,alpha=1e-4,fit_intercept=False,max_iter=1000).fit(A[expl]/s_,sstar[expl],sample_weight=sw)
    sh=(A/s_)@hr.coef_; sc=score(sh[conf],conf); print(label,len(cols),'feats  CONF %vs orig',rel(sc,b0)); return sh,hr
for lab,cols in (('odd15',odd15),('old24',old24),('old24+new6',old24+new6)):
    fit_eval(cols,None,lab+' unweighted')
fit_eval(old24+new6, np.clip(sd/np.median(sd),0.2,5.0), 'old24+new6 sd-weighted')
```