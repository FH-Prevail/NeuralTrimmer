The headroom analysis shows where the loss is:

| Forecast change | CRPS | MASE |
|---|---|---|
| Model (median bias, 56% coverage) | 0.1298 | 3.73 |
| Re-centred on a drift-last-10 median, spreads ×1.5 | 0.1096 (−16%) | 3.14 (−16%) |
| Spread ×1.5–2 on the model's own median | 0.126 (only −3%) | unchanged |

So the median's trend damping is the dominant failure, and interval width is secondary.

Next I'll look at how the model's forecast slope responds to the input slope in the model's own normalised units (context mean and std, which is the space the network works in). I want to see whether the response is just proportionally small or saturates and is non-monotonic, and how that depends on context length. This tells me what structure to look for inside the network.

```python
# normalised-space view: z-units relative to context mean/std (what the network sees via RevIN)
sd = F1[:,5]; mu_c = F1[:,4]
okn = m13 & (sd>0)
zl = (last-mu_c)/sd                       # normalised last value
zrec = (last - c6)/5/sd                   # normalised recent slope per year (last 6 values)
zfc = (med - mu_c[:,None])/sd[:,None]     # normalised forecast (6 steps)
zy  = (y - mu_c[:,None])/sd[:,None]
fc_change = (zfc[:,5]-zl)/6               # normalised forecast slope over horizon
ac_change = (zy[:,5]-zl)/6
bins = np.quantile(zrec[okn], np.linspace(0,1,11))
print('bin of normalised recent slope | n | median recent | median fc slope | median actual slope | median fc/recent')
for a,b in zip(bins[:-1], bins[1:]):
    m = okn & (zrec>=a) & (zrec<=b)
    print('%7.3f..%7.3f n=%5d rec=%6.3f fc=%6.3f act=%6.3f' % (a,b,m.sum(), np.median(zrec[m]), np.median(fc_change[m]), np.median(ac_change[m])))
# dependence on position of last value in the range (zl)
print('--- by normalised last value zl (position of last point relative to context mean)')
bins = np.quantile(zl[okn], np.linspace(0,1,9))
for a,b in zip(bins[:-1], bins[1:]):
    m = okn & (zl>=a) & (zl<=b)
    print('%6.2f..%6.2f n=%5d zl=%5.2f  step1 fc-last=%6.3f act=%6.3f | slope fc=%6.3f act=%6.3f' % (a,b,m.sum(),np.median(zl[m]), np.median(zfc[m,0]-zl[m]), np.median(zy[m,0]-zl[m]), np.median(fc_change[m]), np.median(ac_change[m])))
```