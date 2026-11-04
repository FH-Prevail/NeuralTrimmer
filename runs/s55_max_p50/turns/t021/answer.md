This changes my picture of the failure. For clean near-linear contexts (R² > 0.95) the model does continue the trend, with forecast slope at about 0.8–1.0 of the ramp slope. For noisy or curved contexts (R² < 0.8) it forecasts a reversal, with a slope of −0.04 to −0.06 where the actuals continue upward at +0.07 to +0.12. The real series also accelerate: the actual slope is about 1.5× the full-context linear slope even for clean ramps.

So the largest failure is a mean-reversion response in non-smooth contexts. I'll test this directly in normalised units. For each horizon I'll regress the forecast's change from the last value on the last value's position relative to the context mean and on the recent slope, separately for smooth and noisy contexts, and compare with the same regression for the actual outcomes. A strongly negative coefficient on the last value's position that grows with horizon would be the mean-reversion signature.

```python
def reg(Xcols, yv, m):
    X = np.column_stack([np.ones(m.sum())]+[c[m] for c in Xcols])
    b, *_ = np.linalg.lstsq(X, yv[m], rcond=None); return b
smooth = okk & (r2lin>=0.9); noisy = okk & (r2lin<0.8)
print('horizon | group | model: const, b_zl, b_zrec | actual: const, b_zl, b_zrec')
zrec1 = (last-c6)/5/sd
for nm, g in [('smooth R2>=.9', smooth), ('noisy R2<.8', noisy), ('all', okk)]:
    for h in [0,2,5]:
        bm = reg([zl1, zrec1], zfc[:,h]-zl1, g); ba = reg([zl1, zrec1], zy[:,h]-zl1, g)
        print(f'h={h+1} {nm:14s} n={g.sum():5d} | model {bm[0]:6.3f} {bm[1]:6.3f} {bm[2]:6.3f} | actual {ba[0]:6.3f} {ba[1]:6.3f} {ba[2]:6.3f}')
# nonparametric: median model step-6 change vs actual by zl bins within noisy windows
print('--- noisy windows: bins of zl (last position rel. to context mean): median model 6-step change, actual 6-step change')
bins = np.quantile(zl1[noisy], np.linspace(0,1,7))
for a_,b_ in zip(bins[:-1],bins[1:]):
    m = noisy&(zl1>=a_)&(zl1<=b_)
    print('zl %5.2f..%5.2f n=%4d  model %6.3f  actual %6.3f' % (a_,b_,m.sum(),np.median(zfc[m,5]-zl1[m]),np.median(zy[m,5]-zl1[m])))
```