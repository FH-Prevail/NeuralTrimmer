The first diagnosis is consistent across context lengths: the forecast slope is about 0.1 scale units per year while the actual median is about 0.87, and the sensitivity to the recent slope is about 0.3 against about 0.7 for the actuals. For contexts of up to about 14 values (a single partial patch) the model's response to the recent slope is essentially zero, with a coefficient of about −0.05 to 0.13.

Before looking inside the network I want to know how much headroom each part has: centring (the median's bias and slope) versus interval width. Using only stored forecasts and simple drift baselines, I'll compute CRPS-style losses for the model's own quantiles after re-centring them on a drift forecast, and after widening them. I'll restrict to context length ≥ 13, since the real evaluation has contexts of at least 13.

```python
taus = np.arange(1,10)/10.
def wql(qf, yy):
    # qf: (n,6,9), yy: (n,6) -> per-window sum over horizon, quantiles of 2*|(y-f)*(1{y<=f}-tau)|, averaged over taus
    e = yy[:,:,None]-qf
    loss = 2*np.abs(e*((yy[:,:,None]<=qf).astype(float)-taus[None,None,:]))
    return loss.sum(axis=1).mean(axis=1)   # sum over horizon, mean over q  -> (n,)
m13 = ok & (Lc>=13)
print('windows ctx>=13:', m13.sum())
base_crps = wql(q, y)[m13].sum()/np.abs(y[m13]).sum()
print('model CRPS (my calc)', base_crps, ' tool-saved ql_sum-based:', (z['ql_sum'][m13].sum()/z['abs_y'][m13].sum()))
print('model MASE', np.mean(z['mase'][m13]))
# Re-centre quantiles on a drift-type median (oracle-free baseline): last + slope*h, slope from full context, damp variants
def drift_med(i, n=None, damp=1.0):
    iid=str(z['item_id'][i]); k=int(z['origin'][i]); c=hist[iid][:len(hist[iid])-k]
    c_=c if n is None else c[-n:]
    s=(c_[-1]-c_[0])/(len(c_)-1)
    return c[-1]+s*np.cumsum(damp**np.arange(1,7))
idx = np.where(m13)[0]
DM = np.array([drift_med(i, None) for i in idx]); DM10 = np.array([drift_med(i, 10) for i in idx])
qm = q[idx]; med_m = qm[:,:,4:5]
spread = qm - med_m   # model's spreads around its own median
yy = y[idx]
den = np.abs(yy).sum()
def crps_of(qf): return wql(qf, yy).sum()/den
def mase_of(medf):
    s = sc[idx]; return np.mean(np.abs(yy-medf).mean(axis=1)/s)
print('model                      CRPS %.4f MASE %.3f cov %.3f' % (crps_of(qm), mase_of(med_m[:,:,0]), np.mean((yy>=qm[:,:,0])&(yy<=qm[:,:,8]))))
for nm, D in [('drift full', DM), ('drift last10', DM10)]:
    for w in [1.0, 1.5, 2.0, 2.5]:
        qf = D[:,:,None] + w*spread
        print('%-12s spread x%.1f  CRPS %.4f MASE %.3f cov %.3f' % (nm, w, crps_of(qf), mase_of(D), np.mean((yy>=qf[:,:,0])&(yy<=qf[:,:,8]))))
for w in [1.0,1.5,2.0,2.5]:
    qf = med_m + w*spread
    print('model-median spread x%.1f  CRPS %.4f cov %.3f' % (w, crps_of(qf), np.mean((yy>=qf[:,:,0])&(yy<=qf[:,:,8]))))
```