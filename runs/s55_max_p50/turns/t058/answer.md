The attribution shows where the gating happens. Along the readout direction, per unit of context slope:

| Layer | Clean (monotone) | Noisy |
|---|---|---|
| M19 | +1.78 | +0.29 |
| M1 | +0.62 | −0.74 |
| M0 | +0.78 | −0.05 |
| M18 | +0.88 | +0.29 |
| M3 | +0.70 | +0.14 |
| Total over all sublayers | +2.89 | −1.15 |

The attention outputs A18/A19 partly compensate. So a handful of MLPs write the trend extrapolation for monotone contexts and fail to do so for noisy ones, which are the typical real yearly series. Before choosing a causal test, I want to know which pattern in the context the model mis-weights. I'll regress both the model's forecast change and the actual future change on the last eight yearly differences, all in σ units, to see whether it is momentum, mean reversion or old versus recent changes.

```python
import numpy as np
# lag regression: change from last value at h=3 and h=6 on the last 8 differences (in sigma units) for windows with L>=16
sel = np.where(okw & (W.L.values>=16))[0]
K=8
Dm = np.zeros((len(sel),K))
for r,j in enumerate(sel):
    c = ctx[j]; dd = np.diff(c)[::-1][:K]     # dd[0] = most recent diff
    Dm[r,:] = dd/W.sd.values[j]
Es = ~W.conf.values[sel]
def lagfit(target):
    X = np.c_[np.ones(Es.sum()), Dm[Es]]
    b,*_ = np.linalg.lstsq(X, target[Es], rcond=None)
    pred = X@b
    r2 = 1-((target[Es]-pred)**2).sum()/((target[Es]-target[Es].mean())**2).sum()
    return b, r2
for h in (1,3,6):
    cm = (fn[sel,h-1]-lastn[sel]); ca = (yn[sel,h-1]-lastn[sel])
    bm, r2m = lagfit(cm); ba, r2a = lagfit(ca)
    print(f'h={h}  model  coef(lag1..8) {np.round(bm[1:],2)} const {bm[0]:.2f} R2 {r2m:.2f}')
    print(f'      actual coef(lag1..8) {np.round(ba[1:],2)} const {ba[0]:.2f} R2 {r2a:.2f}')
# ideal for pure drift: change(h) = h * mean(all diffs) ; with last 8 diffs only: h/8 each
print('n windows', len(sel))
```