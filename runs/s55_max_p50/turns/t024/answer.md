Neuron-level attribution is diffuse: the top 10 neurons carry only 10–27% of the signal, with one exception, layer 18 neuron 854. So the reversion is not a handful of hero neurons, and I should look for a more structural mechanism before editing.

One hypothesis comes from the saturation pattern: the forecast slope plateaus near 0.1 per year however steep the trend, and strong end-of-context jumps are forecast to revert. Possibly the network keeps its normalised outputs within a typical training range of about ±2.5 std of the context. I'll check this on the stored forecasts by looking at the distribution of the model's 6-step normalised forecast against the last value and against the actual outcome, to see whether a ceiling exists.

```python
zf5 = zfc[:,5]; zy5 = zy[:,5]
g = okk
print('percentiles of normalised value:  p50   p90   p99  p99.9 max')
for nm, v in [('last value zl', zl1[g]), ('model 6-step fc', zf5[g]), ('actual 6-step y', zy5[g]), ('model 1-step fc', zfc[g,0])]:
    print('%-16s' % nm, np.round(np.percentile(v,[50,90,99,99.9,100]),2))
# how does model forecast level relate to last value for high zl
print('--- bins of zl: model 1-step & 6-step normalised forecast vs actual (medians)')
bins = np.array([-5,-1,0,1,1.5,1.8,2.0,2.2,2.5,3,6])
for a_,b_ in zip(bins[:-1],bins[1:]):
    m = g&(zl1>=a_)&(zl1<b_)
    if m.sum()<30: continue
    print('zl %4.1f..%4.1f n=%5d | zl=%5.2f | model h1 %5.2f h6 %5.2f | actual h1 %5.2f h6 %5.2f | frac of model h6 above zl: %.2f' % (a_,b_,m.sum(),np.median(zl1[m]),np.median(zfc[m,0]),np.median(zf5[m]),np.median(zy[m,0]),np.median(zy5[m]), np.mean(zf5[m]>zl1[m])))
# the theoretical max of normalised last value for a context of N points is sqrt(N-1); check headroom
print('max possible z for N=20:', np.sqrt(19), ' N=30:', np.sqrt(29))
```