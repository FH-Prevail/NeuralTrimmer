The 18,000 windows come from 9,000 items at origins 6 and 7. The targets match the history slices, and the EXPL/CONF split is roughly half and half. Next I'll write my own CRPS and MASE functions and check that they reproduce the tool's numbers (0.13892 and 3.8899) on the saved forecasts. Then I'll test offline corrections of the form `f + c·h·slope`, fitting c on EXPL only and scoring on CONF.

```python
import numpy as np
qs = np.arange(1,10)/10
def crps_w(Yt, Qf):
    # per-window sum over years and quantiles-mean of 2*|(y-f_q)*(1{y<=f_q}-q)|
    d = Yt[:,:,None]-Qf
    ind = (Yt[:,:,None] <= Qf).astype(float)
    ql = 2*np.abs(d*(ind-qs[None,None,:]))
    return ql.mean(2).sum(1)          # (n,)  mean over q, sum over years
def score(Yt, Qf, scale, mask=None):
    if mask is None: mask = np.ones(len(Yt),bool)
    ok = mask & (scale>0)
    c = crps_w(Yt[ok], Qf[ok]).sum()/np.abs(Yt[ok]).sum()
    mase = (np.abs(Yt[ok]-Qf[ok][:,:,4])/scale[ok,None]).mean()
    return c, mase
print('check all  :', score(Y,Q,scale), ' tool: 0.13892 3.8899')
print('ql_sum check:', z['ql_sum'].sum()/z['abs_y'].sum(), (z['ql_sum'][:5], crps_w(Y,Q)[:5]))
E = ~W.conf.values; C = W.conf.values
print('EXPL', score(Y,Q,scale,E), ' CONF', score(Y,Q,scale,C))
# recent slopes of contexts
def slope_m(c,m):
    m=min(m,len(c)-1); return (c[-1]-c[-1-m])/m
for m in (1,2,3,5,8):
    W[f'd{m}'] = [slope_m(c,m) for c in ctx]
W['dall'] = [(c[-1]-c[0])/(len(c)-1) for c in ctx]
H = np.arange(1,7)[None,:]
f50 = Q[:,:,4]
for name in ['d1','d2','d3','d5','d8','dall']:
    d = W[name].values[:,None]
    res=[]
    for cc in (0,0.25,0.5,0.75,1.0,1.5):
        Qc = Q + cc*H[:,:,None]*d[:,:,None]
        res.append((cc,)+tuple(np.round(score(Y,Qc,scale,E),4)))
    print(name, res)
```