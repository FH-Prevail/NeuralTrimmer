The regression makes the mechanism explicit. In noisy contexts the model's 6-step change relative to the last value has a coefficient of −0.21 on the last value's position and −1.04 on the recent slope, while the actual outcomes have +0.20 and +1.14. So for non-smooth series the model mean-reverts and reverses momentum, whereas real M4 yearly series persist. For smooth ones it extrapolates in the right direction but at about 45% of the gain (2.2 vs 4.8).

So the largest failure is reversion toward the context mean. To locate it, I'll decompose the readout by component again, this time contrasting noisy against smooth windows among up-trending ones, so that what differs is how smooth the series is and not its slope. Components whose contribution drops most for noisy windows are candidates for implementing the reversion.

```python
LF2 = lin_feats(ids2, org2)
bn2, r2lin2, nr2 = LF2.T
ok3 = ok2 & ~np.isnan(bn2)
up = ok3 & (zrec2>0.05)
smooth2 = up & (r2lin2>=0.9); noisy2 = up & (r2lin2<0.8)
print('up windows', up.sum(), 'smooth', smooth2.sum(), 'noisy', noisy2.sum())
print('T mean: smooth %.3f noisy %.3f ; zrec mean: smooth %.3f noisy %.3f ; zl mean: smooth %.2f noisy %.2f' % (T[smooth2].mean(), T[noisy2].mean(), zrec2[smooth2].mean(), zrec2[noisy2].mean(), zl2[smooth2].mean(), zl2[noisy2].mean()))
rows=[]
for k in comp:
    c = contrib[k]
    rows.append((k, c[smooth2].mean(), c[noisy2].mean(), c[noisy2].mean()-c[smooth2].mean()))
rows.sort(key=lambda r: r[3])
print('component | mean contrib smooth | noisy | diff(noisy-smooth)   [readout units = normalised slope]')
for r in rows[:10]: print('%-7s %8.4f %8.4f %8.4f' % r)
print('...')
for r in rows[-6:]: print('%-7s %8.4f %8.4f %8.4f' % r)
print('total diff', sum(r[3] for r in rows))
```