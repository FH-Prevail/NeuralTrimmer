Three findings:

- **v3c failed outright.** Its median shifts are negatively correlated with v3b-1's (corr -0.4 at h=1), so the per-horizon free design pushed in the wrong direction. I'll drop it, and v3b-1 stays as the best edit.
- **Origin-0 estimate is lower.** Reweighted to the origin-0 context-length distribution, v3b-1's expected gain is about -13.4% (CONF) to -14.2% (all) in CRPS and about -15% in MASE.
- **Gains shrink with context length.** CRPS gain falls from -18..-21% (ctx 13-32) to -10% (33-48), -1.8% (49-80) and -1.3% (81+, with MASE +37% on only 38 windows). The evaluation has more long contexts than my windows, so this is where the remaining loss is.

Before investing in a rebuild, I'll check offline how much room there is. For each context-length bin I'll fit a linear correction of the original median from exact odd features of the history (EXPL fit, CONF test) and compare it with what v3b-1 realized. If the ceiling for long contexts is far better than the realized gain, that is worth chasing.

```python
import numpy as np, pandas as pd
hist = dict(zip(P['item_id'].astype(str), P['history']))
n = len(ids)
U = []; last = np.zeros(n); sig = np.zeros(n); scl = np.zeros(n); ok = np.zeros(n,bool)
Fe = np.zeros((n, 12))
for i,(s,k) in enumerate(zip(ids, org)):
    hs = np.asarray(hist[str(s)], float); L = len(hs)-k
    c = hs[:L]; yt = hs[L:L+6]
    ok[i] = np.allclose(yt, y[i])
    m_, sd_ = c.mean(), c.std()
    if sd_==0: sd_=1.0
    u = (c-m_)/sd_
    last[i]=c[-1]; sig[i]=sd_; scl[i]=np.abs(np.diff(c)).mean() if L>1 else 1.0
    def sl(kk): kk=min(kk,L-1); return (u[-1]-u[-1-kk])/kk
    du = np.diff(u)
    Fe[i] = [ (u[-1]-u[0])/(L-1), sl(2), sl(4), sl(8), sl(16), du[-1], u[-1], du[-2] if L>2 else 0, np.std(du), np.abs(du).mean(), L, np.median(du)]
print('windows reproduced from history:', ok.mean())
mase_chk = (np.abs(y - D['orig']['q'][:,:,4]).mean(1)/scl)
print('mase check max abs err', np.abs(mase_chk-D['orig']['mase']).max())
# targets in sigma units relative to last value
Zt = (y-last[:,None])/sig[:,None]
qo = D['orig']['q'].astype(float); qb = D['v3b1']['q'].astype(float)
Fo = (qo[:,:,4]-last[:,None])/sig[:,None]
Dres = Zt - Fo            # what the original median missed (sigma units)
pos = np.array([np.all(np.asarray(hist[str(s)],float)>=0) for s in ids])
def eval_shift(shift, m, clip=True):
    """translate original fan by shift (sigma units, (n,6)) on mask m; return crps, mase"""
    q = qo + (shift*sig[:,None])[:,:,None]
    if clip: q = np.where(pos[:,None,None], np.maximum(q,0), q)
    ql = ql_win(q, y); cr = ql[m].sum()/D['orig']['abs_y'][m].sum()
    ms = (np.abs(y-q[:,:,4]).mean(1)/scl)[m].mean()
    return cr, ms
from sklearn.linear_model import Ridge
vol = Fe[:,8]
def oddfeat(F, which):
    # odd features: slopes, last diffs, level; plus products with vol-bins (even gate)
    base = F[:,[0,1,2,3,4,5,6,7]]
    g = [np.clip(vol/0.3,0,2)[:,None]*base[:,[0,3,5]]]
    return np.hstack([base]+g)
tr = ~CONF; te = CONF
print('bin | n_te | orig crps | v3b1 | oracle-linear(fit EXPL same bin) | mase orig/v3b1/oracle')
for a,b in [(13,16),(17,20),(21,26),(27,32),(33,48),(49,999)]:
    mb = (ctx>=a)&(ctx<=b)
    Xf = oddfeat(Fe, None)
    shift = np.zeros((n,6))
    for hh in range(6):
        r = Ridge(alpha=30.0, fit_intercept=False).fit(Xf[tr&mb], Dres[tr&mb,hh])
        shift[:,hh] = Xf@r.coef_
    m = te&mb
    co, mo = eval_shift(np.zeros((n,6)), m); cb = crps('v3b1',m); mb_ = mase('v3b1',m)
    cs, ms = eval_shift(shift, m)
    print(f'{a}-{b}: {m.sum():5d} | {co:.4f} | {cb:.4f} ({100*(cb/co-1):+.1f}%) | {cs:.4f} ({100*(cs/co-1):+.1f}%) | mase {mo:.3f}/{mb_:.3f}/{ms:.3f}')
```