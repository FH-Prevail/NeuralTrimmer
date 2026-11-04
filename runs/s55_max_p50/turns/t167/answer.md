v3b-1 holds up on the held-out CONF items, where the decoders were never fitted: CRPS -16.3% and MASE -17.6%, against -17.7% / -18.2% on EXPL. About 1.4 points of CRPS gain is in-sample, so the honest figure is around -16%.

Now I'll look at where the remaining loss sits for v3b-1: gains by context-length bin (ctx at least 13, as in real evaluation), reweighted to the origin-0 length distribution, and quantile calibration per horizon. I'll also test whether v3c's failure was a gain or saturation problem or something else, by regressing its median shift on v3b-1's.

```python
import numpy as np, pandas as pd
P = PRACTICE
lens = P['length'].values
def rel(nm, m, ref='orig'):
    return 100*(crps(nm,m)/crps(ref,m)-1), 100*(mase(nm,m)/mase(ref,m)-1)
bins = [(13,16),(17,20),(21,26),(27,32),(33,48),(49,80),(81,999)]
print('CONF only, ctx bins: n, orig crps, v3b1 crps rel%, mase rel%, | v3a rel%')
for a,b in bins:
    m = CONF&(ctx>=a)&(ctx<=b)
    r = rel('v3b1',m); r2 = rel('v3a',m)
    print(f'{a}-{b}: n={m.sum():5d} crps_o={crps("orig",m):.4f} v3b1 {r[0]:+.1f}% / {r[1]:+.1f}% | v3a {r2[0]:+.1f}% / {r2[1]:+.1f}%')
# reweight windows (ctx>=13) to the origin-0 length distribution (ctx = full length)
edges = np.array([13,14,15,16,17,18,19,20,22,24,26,28,30,33,36,40,45,50,60,70,80,100,150,400])
def hist(v): return np.histogram(v, bins=edges)[0].astype(float)
ph0 = hist(lens[lens>=13]); ph0/=ph0.sum()
sel = ctx>=13
phw = hist(ctx[sel]); phw/=phw.sum()
wbin = np.where(phw>0, ph0/np.maximum(phw,1e-12), 0)
bi = np.clip(np.digitize(ctx, edges)-1, 0, len(wbin)-1)
w = np.where(sel, wbin[bi], 0.0)
def wcrps(nm, m): return (w*m*D[nm]['ql_sum']).sum()/(w*m*D[nm]['abs_y']).sum()
def wmase(nm, m): return (w*m*D[nm]['mase']).sum()/(w*m).sum()
for lab,m in [('CONF',CONF),('ALL',np.ones(len(ids),bool))]:
    print('reweighted to origin-0 length dist,', lab, {nm:(round(wcrps(nm,m),5), round(wmase(nm,m),3)) for nm in ['orig','v3a','v3b1']},
          ' rel v3b1: crps %.2f%% mase %.2f%%' % (100*(wcrps('v3b1',m)/wcrps('orig',m)-1), 100*(wmase('v3b1',m)/wmase('orig',m)-1)))
# calibration: fraction y<=f_q per h, for orig and v3b1 (CONF, ctx>=13)
m = CONF&(ctx>=13)
for nm in ['orig','v3b1']:
    q = D[nm]['q'][m].astype(float); yy = y[m][:,:,None]
    frac = (yy<=q).mean(0)   # (6,9)
    print(nm, 'P(y<=f_q) by h (rows) at q=.1,.5,.9:'); print(np.round(frac[:,[0,4,8]],3).T)
    print('   cover 10-90 by h', np.round(((yy[:,:,0]>=q[:,:,0])&(yy[:,:,0]<=q[:,:,8])).mean(0),3))
# v3c autopsy: shifts of median vs original, regress on v3b1 shift
med = lambda nm: D[nm]['q'][:,:,4].astype(float)
sb = med('v3b1')-med('orig'); sc = med('v3c')-med('orig'); sa = med('v3a')-med('orig')
scale = np.abs(np.diff(np.stack([np.zeros(len(ids))]*1),axis=0)).sum()  # placeholder (unused)
sd = np.nanstd(sb,axis=0)
for hh in range(6):
    c = np.corrcoef(sb[:,hh], sc[:,hh])[0,1]; slope = (sb[:,hh]*sc[:,hh]).sum()/(sb[:,hh]**2).sum()
    ca = np.corrcoef(sb[:,hh], sa[:,hh])[0,1]
    print(f'h={hh+1}: corr(v3c shift, v3b1 shift)={c:.3f} slope={slope:.2f}; corr(v3a,v3b1)={ca:.3f}')
```