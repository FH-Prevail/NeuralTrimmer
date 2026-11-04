This is a strong lead. Adding `c·h·slope` to the model's forecast, where slope is the average yearly change over the whole context, cuts EXPL CRPS from 0.1385 to 0.1211 (−12.6%) and MASE from 3.83 to 3.32 (−13%) at c≈0.75–1.0. So the dominant failure is that the network under-extrapolates trends. The gain follows the series' own trend, so it is not a global shift. Before looking inside the network, I want to know where the damping is concentrated: by context length (one real patch versus several), category, trend direction and trend size. I'll measure the model's realised slope ratio against the actual one per group, still offline.

```python
import numpy as np, pandas as pd
d = W['dall'].values; s = W['scale'].values; Lw = W['L'].values
ok = s>0
dn = d/np.where(ok,s,1)            # whole-context slope in scale units
fch = (f50 - last[:,None])/np.where(ok,s,1)[:,None]      # model median change from last obs, scale units
ach = (Y - last[:,None])/np.where(ok,s,1)[:,None]
hh = np.arange(1,7)[None,:]
def ratio(mask):
    m = mask & ok
    x = (dn[m,None]*hh).ravel()
    return (np.sum(x*fch[m].ravel())/np.sum(x*x), np.sum(x*ach[m].ravel())/np.sum(x*x), m.sum())
bins = [(0,13),(14,17),(18,20),(21,26),(27,32),(33,48),(49,64),(65,300)]
print('L-bucket   model_slope_ratio  actual_slope_ratio  n   (fit through origin on h*dall)')
for a,b in bins:
    print((a,b), np.round(ratio((Lw>=a)&(Lw<=b)),3))
print('by category')
for c in sorted(W.category.unique()):
    print(c, np.round(ratio((W.category==c).values),3))
print('by trend size (|dn| quantile) and sign')
q = np.quantile(np.abs(dn[ok]), [0,.25,.5,.75,.9,1.0])
for i in range(5):
    mm = (np.abs(dn)>=q[i])&(np.abs(dn)<=q[i+1])
    print('abs trend bucket', i, np.round(q[i],2), np.round(q[i+1],2), 'up', np.round(ratio(mm&(dn>0)),3), 'down', np.round(ratio(mm&(dn<0)),3))
# share of loss by trend bucket (EXPL+CONF all windows)
l = z['ql_sum']; tot=l.sum()
for i in range(5):
    mm = (np.abs(dn)>=q[i])&(np.abs(dn)<=q[i+1])
    print('loss share bucket',i, np.round(l[mm].sum()/tot,3), ' n', mm.sum())
```