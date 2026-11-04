In σ units (the context's own std), the model's 6-step change from the last value is about 0.1–0.3σ in every length bucket, and −0.1σ for L≤13. The actual change is 0.8–2.7σ. So the forecasts are pulled to a nearly flat path. Two different mechanisms could produce this, and they would need different repairs: weak response to the context's slope, or mean reversion toward the context mean, where the last value is far above that mean in a trending series. I'll separate them with a regression in normalized units on EXPL windows. For both the model's forecast and the actual outcome, I regress the change from the last value on the context slope times horizon and on the last value's distance from the context mean.

```python
import numpy as np, pandas as pd
okw = (W.scale.values>0)&(W.sd.values>1e-9)&np.isfinite(W.ns.values)
E = (~W.conf.values)&okw
ns_ = W.ns.values; lastn = ln_
def reg(target, mask, h):
    X = np.c_[np.ones(mask.sum()), h*ns_[mask], lastn[mask]]
    b,*_ = np.linalg.lstsq(X, target[mask], rcond=None)
    pred = X@b; r2 = 1-((target[mask]-pred)**2).sum()/((target[mask]-target[mask].mean())**2).sum()
    return np.round(b,3), round(r2,3)
print('h  | model: [const, coef on h*ns, coef on last_norm], R2 | actual: same')
for h in (1,3,6):
    dm = fn[:,h-1]-lastn; da = yn[:,h-1]-lastn
    print(h, reg(dm,E,h), reg(da,E,h))
print('--- by L bucket, h=6')
for a,b in [(0,13),(14,20),(21,32),(33,64),(65,300)]:
    mk = E & (W.L.values>=a)&(W.L.values<=b)
    print((a,b), mk.sum(), 'model', reg(fn[:,5]-lastn,mk,6), 'actual', reg(yn[:,5]-lastn,mk,6))
# how do last_norm and ns relate? (ramp: last_norm ~ 1.7)
print('corr(last_norm, ns)=', np.corrcoef(lastn[E], ns_[E])[0,1], ' mean last_norm', lastn[E].mean().round(3), ' ns mean', ns_[E].mean().round(3))
```