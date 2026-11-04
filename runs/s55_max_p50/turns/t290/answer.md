The edited model's median tracks the actual median change closely in every volatility bin (+1.10, +1.53, +1.30, +0.94, +0.34 against actual +1.03, +1.44, +1.11, +0.76, +0.35 sigma along the drift). The original reversed the drift in volatile series (−0.21, −0.45). That is clean evidence for the report. 

The biggest remaining uncertainty is how the practice windows (origins ≥6) relate to the real evaluation at origin 0. I'm testing that with a known reference point: the published M4 yearly naive MASE of about 3.97. I compute the naive last-value MASE on our practice windows at origins 6 to 13. If it rises toward earlier origins and extrapolates to roughly 3.97 at origin 0, then trends are at least as persistent at the evaluation point, which supports the current strength.

```python
def naive_mase_by_origin(origins, minctx=13):
    res = {}
    for k in origins:
        vals_n, vals_d, vals_l = [], [], []
        for h in PRACTICE['history'].values:
            n = len(h)
            if n-k < minctx: continue
            c = np.asarray(h[:n-k], float); y = np.asarray(h[n-k:n-k+6], float)
            sc_ = np.abs(np.diff(c)).mean()
            if sc_ == 0: continue
            vals_n.append(np.abs(y-c[-1]).mean()/sc_)
            # whole-context mean drift extrapolation from last value
            dr = (c[-1]-c[0])/(len(c)-1)
            vals_d.append(np.abs(y-(c[-1]+dr*np.arange(1,7))).mean()/sc_)
            # ratio actual 6-step change / (6*context drift), median signed along drift
            vals_l.append(((y[-1]-c[-1])*np.sign(dr))/(6*abs(dr)+1e-12) if abs(dr)>1e-9 else np.nan)
        res[k] = (len(vals_n), np.mean(vals_n), np.mean(vals_d), np.nanmedian(vals_l))
    return res
r = naive_mase_by_origin([6,7,8,9,10,11,12,13])
print('origin  n  naiveMASE  driftMASE  median(actual6/drift6)')
for k,v in r.items(): print(k, v[0], round(v[1],3), round(v[2],3), round(v[3],3))
print('(published M4 yearly test, from memory: Naive1 MASE ~3.97, Theta ~3.37, Damped ~3.38, Holt ~3.77, ES-RNN ~2.98)')
```