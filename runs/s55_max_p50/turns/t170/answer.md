The linear exact-feature oracle with the model's own forecast reaches about -13.8% pooled, while v3b-1 realizes -15.7% on the same windows, so v3b-1 is already at or beyond that ceiling for the median shift. It is worse than the oracle only in 21-32, by about 1-2 points. In the long bins (33+) v3b-1 even beats the oracle, so the long-context weakness is an information limit, not a decoding flaw.

The CRPS gain beyond the median shift therefore probably comes from fan shape. The last output also showed that v3b-1's quantiles are still under-dispersed on both tails: 17% of actuals fall below q10 and 26 to 14% above q90, depending on horizon. I'll decompose v3b-1's CRPS into the median shift plus translation of the original fan versus its changed fan shape, and measure how much a per-horizon, per-bin spread recalibration around the median could still buy (fit on EXPL, tested on CONF). That bounds what calibration could add and shows how the edit already changes widths.

```python
def crps_q(q, m):
    return ql_win(q, y)[m].sum()/D['orig']['abs_y'][m].sum()
m_c = CONF&(ctx>=13)
# decomposition: orig fan translated by v3b1's median shift vs v3b1's own fan
qt = qo + (qb[:,:,[4]]-qo[:,:,[4]])
qt = np.where(pos[:,None,None], np.maximum(qt,0), qt)
print('CONF ctx>=13: orig %.5f | orig fan translated to v3b1 median %.5f | v3b1 own fan %.5f' % (crps_q(qo,m_c), crps_q(qt,m_c), crps_q(qb,m_c)))
# widths (q90-q10) in sigma units
wo = (qo[:,:,8]-qo[:,:,0])/sig[:,None]; wb = (qb[:,:,8]-qb[:,:,0])/sig[:,None]
print('mean width q10-q90 by h: orig', np.round(wo[m_c].mean(0),2), ' v3b1', np.round(wb[m_c].mean(0),2), ' ratio', np.round((wb[m_c].mean(0)/wo[m_c].mean(0)),3))
# spread recalibration oracle around the median: q' = med + s*(q-med)
def scaled(q, s_h, upper=None, lower=None):
    med = q[:,:,[4]]
    s = np.asarray(s_h)[None,:,None]*np.ones((1,1,9))
    if upper is not None: s = np.where(np.arange(9)[None,None,:]>4, s*upper, s)
    if lower is not None: s = np.where(np.arange(9)[None,None,:]<4, s*lower, s)
    out = med + s*(q-med)
    return np.where(pos[:,None,None], np.maximum(out,0), out)
for nm_, qq in [('orig',qo),('v3b1',qb)]:
    res = []
    for s in [1.0,1.2,1.4,1.6,1.8]:
        res.append((s, round(crps_q(scaled(qq,[s]*6), m_c),5)))
    print(nm_, 'global spread scale ->', res)
# per-h best scale on EXPL, evaluate on CONF (v3b1)
m_e = (~CONF)&(ctx>=13)
grid = np.arange(0.8,2.45,0.1)
best_s = []
for hh in range(6):
    vals = []
    for s in grid:
        sv = np.ones(6); sv[hh]=s
        q_ = scaled(qb, sv)
        ql = (2*np.abs((y[:,hh,None]-q_[:,hh,:])*(((y[:,hh,None]<=q_[:,hh,:]).astype(float))-QS[None,:]))).mean(1)
        vals.append(ql[m_e].sum())
    best_s.append(grid[int(np.argmin(vals))])
print('per-h optimal spread scale (EXPL fit), v3b1:', np.round(best_s,2))
print('v3b1 CONF crps %.5f -> per-h scaled %.5f (%.2f%%)' % (crps_q(qb,m_c), crps_q(scaled(qb,best_s),m_c), 100*(crps_q(scaled(qb,best_s),m_c)/crps_q(qb,m_c)-1)))
# asymmetric tails: upper vs lower separate global scales
for up,lo in [(1.0,1.0),(1.3,1.0),(1.0,1.3),(1.5,1.2),(1.6,1.3)]:
    q_ = scaled(qb, best_s, upper=up, lower=lo)
    print('v3b1 per-h scaled * (upper %.1f, lower %.1f): CONF crps %.5f'%(up,lo,crps_q(q_,m_c)))
```