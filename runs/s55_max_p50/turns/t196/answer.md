That run died. The 4-layer ridge with 10,240 features needed far too much time, and the kernel restart wiped the variables again. I'll keep jobs small from now on. The multi-layer decode idea isn't worth that cost anyway, since it would need an edit of MLP18 as well for at best a modest R² gain.

A cheaper idea concerns the shift's horizon profile. The edit's profile is the natural slope pattern, about [.17, .34, .53, .72, .88, 1.0]. My earlier analysis suggested the optimal profile is more convex, since accelerating series gain most at the late horizons. Changing the profile only needs a new output direction ω (the natural pattern for a different horizon profile), with no new decoders. First I'll check the potential offline. I'll reload the fwd_11 forecasts and ask, for the realized h=6 shift s6, what per-horizon correction b_h·s6 a robust regression would add (fit on EXPL, tested on CONF), and what that is worth in CRPS and MASE.

```python
import os, json, hashlib, numpy as np, pandas as pd, torch, time
from sklearn.linear_model import HuberRegressor
P = PRACTICE
hist = dict(zip(P['item_id'].astype(str), P['history']))
QS = np.arange(1,10)/10
def lf(k, which):
    z = np.load(f'/work/fwd_{k}/forecast_{which}.npz', allow_pickle=True); return {a: z[a] for a in z.files}
o11, e11 = lf(11,'original'), lf(11,'edited')
ids = o11['item_id']; org = o11['origin']; ctx = o11['context_length']; y = o11['y']; qo = o11['q'].astype(float); qb = e11['q'].astype(float); absy = o11['abs_y']
n = len(ids)
def md5flag(s): return int(hashlib.md5(s.encode()).hexdigest(),16)%1000
CONF = np.array([md5flag(s)>=500 for s in ids])
last = np.zeros(n); sig = np.zeros(n); scl = np.zeros(n); pos = np.zeros(n,bool); dall = np.zeros(n)
for i,(s,k) in enumerate(zip(ids, org)):
    hs = np.asarray(hist[str(s)], float); L = len(hs)-k; c = hs[:L]
    sd = c.std() or 1.0; last[i]=c[-1]; sig[i]=sd; scl[i]=np.abs(np.diff(c)).mean(); pos[i]=np.all(hs>=0); dall[i]=((c[-1]-c[0])/sd)/(L-1)
def ql_win(q, yy):
    ind = (yy[:,:,None]<=q).astype(float)
    return (2*np.abs((yy[:,:,None]-q)*(ind-QS[None,None,:]))).mean(2).sum(1)
def eval_q(q, m):
    q = np.where(pos[:,None,None], np.maximum(q,0), q)
    return ql_win(q, y)[m].sum()/absy[m].sum(), (np.abs(y-q[:,:,4]).mean(1)/scl)[m].mean()
m13 = ctx>=13
Zh = (y-last[:,None])/sig[:,None]; Eh = (qb[:,:,4]-last[:,None])/sig[:,None]; Oh = (qo[:,:,4]-last[:,None])/sig[:,None]
s_real = Eh-Oh                           # realized shift profile per window (sigma units)
print('median realized shift profile ratio s_h/s_6 (|s6|>.3):', np.round(np.median(s_real[np.abs(s_real[:,5])>.3]/s_real[np.abs(s_real[:,5])>.3][:,[5]],0),3))
tr = (~CONF)&m13; te = CONF&m13
res = Zh - Eh; b = np.zeros(6)
for hh in range(6):
    hr = HuberRegressor(epsilon=1.35, fit_intercept=False, alpha=1e-3, max_iter=200).fit(s_real[tr,5:6], res[tr,hh])
    b[hh] = hr.coef_[0]
print('Huber coefficients b_h of residual (Z-E) on realized shift s6:', np.round(b,3), '  (profile adj: s_h*(1) + b_h*s6)')
base = eval_q(qb, te); 
q_adj = qb + (b[None,:]*s_real[:,[5]]*sig[:,None])[:,:,None]
print('CONF CRPS/MASE: v3b1 (%.5f, %.3f) -> with per-h profile correction (%.5f, %.3f)' % (base[0], base[1], *eval_q(q_adj, te)))
# scalar gain only (b_h same for all h) as reference, and a convexity-only correction: b_h = k*(pi2_h)
pi2 = np.array([-.33,-.48,-.49,-.29,.13,.57])
for kk in [0.1,0.2,0.3,0.5]:
    qq = qb + (kk*pi2[None,:]*s_real[:,[5]]*sig[:,None])[:,:,None]
    print('convexity pi2 coefficient', kk, '-> CONF (%.5f, %.3f)' % eval_q(qq, te))
```