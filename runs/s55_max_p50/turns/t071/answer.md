The realized profile is now what I designed, with a clean linear growth in h: (0.36, 0.76, 1.19, 1.65, 2.07, 2.48) per unit slope against the design's 0.5·h, about 80% of target, the rest lost to decode noise and the post-norm. The gains concentrate where the diagnosis said they should be:

| Trend type | CRPS change |
|---|---|
| Monotone up-trends (dn > 0.7) | −16% to −19% |
| Moderately consistent (dn 0.35–0.7) | −9% |
| Flat or no clear trend | about −2.5% |
| Down-trends (n = 475, 5% of windows) | +3% to +15% worse |

Down-trends get worse because flip invariance forces a symmetric edit, while M4 down-trends flatten out. Before choosing the next dose, I'll ask offline, on EXPL only, how much more `c·h·slope` on top of the edited forecast would help, overall and by group. If the best extra c is large everywhere, I should raise κ; if it differs by group, gating matters.

```python
import numpy as np
H6 = np.arange(1,7)[None,:,None]
def extra_c(mask, cs=(0,0.1,0.2,0.3,0.4,0.5,0.6)):
    out=[]
    for c in cs:
        Qc = Qe6 + c*H6*osl6[:,None,None]
        out.append((c,)+tuple(np.round(score(Y6,Qc,sc6,mask),4)))
    return out
print('ALL EXPL: extra c on top of edited ->', extra_c(E6))
for a,b in [(0,13),(14,20),(21,32),(33,64)]:
    mk = E6 & (W6.L.values>=a)&(W6.L.values<=b)
    r = extra_c(mk); best = min(r, key=lambda t:t[1]); print('L',(a,b), 'best extra c (by CRPS):', best[0], ' CRPS', best[1], ' (c=0:', r[0][1], ')   best by MASE:', min(r,key=lambda t:t[2])[0])
for lo,hi in [(0.98,1.01),(0.7,0.98),(0.35,0.7),(-0.35,0.35),(-1.01,-0.35)]:
    mk = E6 & (dn6>=lo)&(dn6<hi)
    r = extra_c(mk); best = min(r, key=lambda t:t[1]); print('dn',(lo,hi), mk.sum(), 'best extra c (CRPS):', best[0], best[1], '(c=0:', r[0][1], ')  best by MASE:', min(r,key=lambda t:t[2])[0])
# calibration of the edited model by horizon (coverage of 10-90 and of 0.5 quantile)
for nm,Qx in (('orig',Qo6),('edit',Qe6)):
    cov = ((Y6>=Qx[:,:,0])&(Y6<=Qx[:,:,8]))[E6].mean(0); below = (Y6<=Qx[:,:,4])[E6].mean(0)
    print(nm, 'coverage10-90 by h', cov.round(3), ' P(y<=median) by h', below.round(3))
```