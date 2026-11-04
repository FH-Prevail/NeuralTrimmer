Calibration looks sound where it matters. In median terms the edited forecast is close to the actual change in every shift decile above the first (for example C6_med 1.31–1.42 vs A6_med 1.36–1.40 at the top). The one clear miss is the 12% of windows with a negative shift, where the optimal multiplier is only 0.5. That is the up/down asymmetry of M4 (declines continue less than rises), and under flip invariance it cannot be repaired: the model sees only standardized shapes, so level information is simply not there. Other subgroup optima are 0.8–1.0, with 0.6 for context 41–60, which is worth about 0.2 pt at the origin-0 mix.

Before building more, I'll quantify the largest remaining structural idea with exact features: a second shift profile (a curvature-like direction over the 6 steps). The earlier sim suggested about 1.5 pt, but those results never survived a real test. If the exact-feature two-profile oracle doesn't gain at least 0.7 pt over the one-profile oracle (−15.8% on CONF in the sim), I'll drop the idea.

```python
import numpy as np
pi1=pi.copy(); pi2=np.array([-0.33,-0.48,-0.49,-0.29,0.13,0.57])
P=np.stack([pi1,pi2],1); Pinv=np.linalg.inv(P.T@P)@P.T
coef12=(Pinv@res.T).T if False else None
resd=(Y-Q[:,:,4])/sd[:,None]                      # (n,6) residuals in sigma units
S12=(Pinv@resd.T).T                                # per-window LS (s1,s2)
print('mean/std of LS s1,s2 (EXPL):',S12[expl_all].mean(0).round(3),S12[expl_all].std(0).round(3))
def sim2(s1,s2,idx):
    sh=pi1[None,:]*s1[:,None]+pi2[None,:]*s2[:,None]
    q=Q[idx]+(sh*sd[idx,None])[:,:,None]; q=np.maximum(q,0)
    d=Y[idx][:,:,None]-q; ql=(2*np.abs(d*((d<=0)-qs))).mean(2).sum(1); ms=(np.abs(Y[idx]-q[:,:,4])/madraw[idx][:,None]).mean(1)
    w=wts(idx); return dict(crps=ql.sum()/absy[idx].sum(),crps0=(w*ql).sum()/(w*absy[idx]).sum(),mase=ms.mean(),mase0=(w*ms).sum()/w.sum())
A=np.nan_to_num(G[E2].values); s_=A[expl_all].std(0)+1e-9
fits={}
for k,nm in ((0,'s1'),(1,'s2')):
    lo_,hi_=np.percentile(S12[expl_all,k],(5,95)); tg=np.clip(S12[:,k],lo_,hi_)
    c=l2_fit(A[expl_all],tg[expl_all],sw_sd[expl_all],3e-2,s_); fits[nm]=(A/s_)@c
    print(nm,'oracle corr with LS target on CONF: %.3f'%np.corrcoef(fits[nm][conf],tg[conf])[0,1])
b0c=sim2(np.zeros(len(conf)),np.zeros(len(conf)),conf)
def r2_(d): return {k:round(100*(d[k]/b0c[k]-1),2) for k in d}
print('orig CONF',{k:round(v,4) for k,v in b0c.items()})
print('1-profile exact oracle (s1 only):',r2_(sim2(fits['s1'][conf],0*fits['s1'][conf],conf)))
for lam2 in (0.5,1.0):
    print('2-profile exact oracle (s1 + %.1f*s2):'%lam2,r2_(sim2(fits['s1'][conf],lam2*fits['s2'][conf],conf)))
print('check: fitted s1-oracle with pi2 absent equals earlier E2 sim? (earlier -15.83 crps0)')
```