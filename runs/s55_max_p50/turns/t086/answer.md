The window CRPS is reproduced exactly. Next I'll build window features in the model's own units: the context divided by its std, giving slopes over several spans, the last diffs, level deviation and volatility. I'll fit the post-hoc correction of the edited median on EXPL (odd features only, as flip invariance requires) and score it on CONF to see what v2 leaves unexplained.

```python
import numpy as np
from sklearn.linear_model import Ridge
def feats(c):
    c=np.asarray(c,dtype=np.float64); L=len(c); s=c.std(); s=1.0 if s<1e-6 else s
    u=c/s; d=np.diff(u)
    def ols(v):
        n=len(v); t=np.arange(n)-(n-1)/2; return (t*(v-v.mean())).sum()/(t*t).sum() if n>1 else 0.0
    m=min(L,32)
    return dict(sig=s,L=L,ols32=ols(u[-m:]),ols10=ols(u[-10:]),dall=(u[-1]-u[0])/(L-1),dl=d[-1],d3=d[-3:].mean(),d6=d[-6:].mean(),d12=d[-12:].mean(),
                lev=u[-1]-u.mean(),lev5=u[-1]-u[-5:].mean(),vol=d.std(),acc=(d[-3:].mean()-d[-8:-3].mean()) if len(d)>=8 else 0.0)
F=pd.DataFrame([feats(c) for c in ctxs]); F['split']=sp; F['cat']=W.cat.values; F['origin']=org
med_e=qe[:,:,4]
R=(ye-med_e)/F.sig.values[:,None]       # residual of edited median in sigma units
hh=np.arange(1,7)
def design(F,cols,h): return np.stack([F[c].values*h for c in cols],1)
def fit_apply(cols, tr, te, alpha=1.0, wpow=1.0):
    corr=np.zeros((len(F),6))
    for j,h in enumerate(hh):
        X=design(F,cols,h); w=F.sig.values**wpow
        m=Ridge(alpha=alpha,fit_intercept=False).fit(X[tr],R[tr,j],sample_weight=w[tr]/w[tr].mean())
        corr[:,j]=m.predict(X)
    return corr
tr=(F.split=='EXPL').values; te=~tr
def score(corr, mask, base=qe):
    qn=base+ (corr*F.sig.values[:,None])[:,:,None]
    c=crps_win(qn,ye); a=np.abs(ye).sum(1)
    mase_win=None
    return c[mask].sum()/a[mask].sum()
base_e=crps_win(qe,ye)[te].sum()/np.abs(ye).sum(1)[te].sum(); base_o=crps_win(qo,ye)[te].sum()/np.abs(ye).sum(1)[te].sum()
print('CONF CRPS orig %.4f  v2 %.4f'%(base_o,base_e))
for name,cols in [('ols32',['ols32']),('dall',['dall']),('ols32+dall',['ols32','dall']),('+lastdiffs',['ols32','dall','dl','d3','d6','d12']),
                  ('+lev',['ols32','dall','dl','d3','d6','d12','lev','lev5']),('all',['ols32','ols10','dall','dl','d3','d6','d12','lev','lev5','acc'])]:
    corr=fit_apply(cols,tr,te,alpha=1.0)
    print('%-12s CONF CRPS %.4f (%.1f%% vs v2)'%(name,score(corr,te),100*(score(corr,te)/base_e-1)), ' EXPL(in-sample) %.1f%%'%(100*(score(corr,tr)/(crps_win(qe,ye)[tr].sum()/np.abs(ye).sum(1)[tr].sum())-1)))
```