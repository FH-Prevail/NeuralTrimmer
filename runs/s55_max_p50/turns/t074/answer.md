On the original forecasts, the two-feature combination (0.5·h·OLS slope + 0.3·h·last-3-year slope) beats the slope alone on the held-out half, 0.1154 against 0.1175, and the recent slope alone is worse than either. So the data show momentum plus acceleration, and a mixed slope feature is worth building into the next version. Before refining, I'll check the other large lever, interval width. The edited model still covers only 51–72% of outcomes at a nominal 80%. I'll measure offline how much CRPS a rescaling of the quantile spread around the median would buy, and whether the optimum depends on the series (for example, on the volatility of its differences). That decides whether interval repair is worth designing at all.

```python
import numpy as np
qsv = qs
def widen(Qb, w):
    med = Qb[:,:,4:5]
    return med + w*(Qb-med)
base = Qe6
print('EXPL edited-v2: scale spread by w ->', [(w, *np.round(score(Y6, widen(base,w), sc6, E6),4)) for w in (0.8,1.0,1.15,1.3,1.5,1.75)])
# by horizon: best w per horizon (CRPS contribution per horizon)
def crps_h(Qb, mask):
    d = Y6[mask][:,:,None]-Qb[mask]; ind=(Y6[mask][:,:,None]<=Qb[mask]).astype(float)
    ql = 2*np.abs(d*(ind-qsv[None,None,:])); return ql.mean(2).sum(0)/np.abs(Y6[mask]).sum()   # per-horizon contribution
for w in (1.0,1.3,1.6):
    print('w',w,'per-h CRPS contribution', np.round(crps_h(widen(base,w),ok6)*1000,2))
# series-specific: volatility of differences relative to osl-slope (noise-to-signal). Evaluate best w within volatility terciles
volr = sc6/np.where(sdw<np.inf, sdw, 1)       # mean abs diff / sd  (higher = more erratic)
q3 = np.quantile(volr[ok6],[1/3,2/3])
for lab,mk in (('low vol',ok6&(volr<=q3[0])),('mid vol',ok6&(volr>q3[0])&(volr<=q3[1])),('high vol',ok6&(volr>q3[1]))):
    r = [(w,)+tuple(np.round(score(Y6,widen(base,w),sc6,mk),4)) for w in (0.8,1.0,1.2,1.4,1.7,2.0)]
    bw = min(r,key=lambda t:t[1]); print(lab, mk.sum(), 'best w', bw[0], ' CRPS', bw[1], '(w=1:', r[1][1], ')')
# by L bucket
for a,b in [(0,13),(14,20),(21,32),(33,64)]:
    mk = ok6&(W6.L.values>=a)&(W6.L.values<=b)
    r = [(w,)+tuple(np.round(score(Y6,widen(base,w),sc6,mk),4)) for w in (0.8,1.0,1.2,1.4,1.7,2.0)]
    bw = min(r,key=lambda t:t[1]); print('L',(a,b), 'best w', bw[0], bw[1], '(w=1:', r[1][1],')')
```