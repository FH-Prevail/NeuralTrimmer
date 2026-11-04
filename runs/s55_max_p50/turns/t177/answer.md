The learning curve is still rising but flattening. T_v3a decode R² goes 0.828 at 1,000 windows, 0.852 at 2,000, 0.872 at 4,000 and 0.880 at 5,214, so quadrupling the data again would add perhaps 0.02 to 0.03. That is about 0.5% CRPS at best for several passes plus a risky pipeline rebuild, so it stays a fallback.

The more valuable open question for the real evaluation is long series, where my samples are thin (38 windows over 80, 250 over 48). Series with 60 or more years are rarer in M4 but carry weight, and the MASE for the 81+ bin was +37% on 38 windows. I'll count how many practice series fall into each length range so I can design a dedicated forecast pass.

```python
lens = P['length'].values
for a,b in [(13,20),(21,32),(33,48),(49,60),(61,80),(81,100),(101,150),(151,300)]:
    print(f'length {a}-{b}: {((lens>=a)&(lens<=b)).sum()} items ({100*((lens>=a)&(lens<=b)).mean():.1f}%)')
print('median', np.median(lens), ' 90%', np.quantile(lens,.9), ' 99%', np.quantile(lens,.99))
print(open('/work/fwd_12/summary.json').read()[:700])
print(open('/work/long_req.json').read()[:400])
print(open('/work/cal_req.json').read()[:300])
```