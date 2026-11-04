The files hold per-window `ql_sum`, `abs_y`, `mase`, quantiles and context length, which is enough to recompute everything offline. I'll rebuild the CONF/EXPL split and check it by reproducing the earlier honest numbers (v4a on CONF with context at least 13: CRPS -15.98%, MASE -18.4%). Then I'll compute v4b against the original and against v4a on CONF and EXPL, paired with standard errors, plus a reweighting to the context-length mix of the real evaluation windows. I'll also append the fwd_26 summary to the notes.

```python
# Honest CONF-only comparison of v4b (fwd_26) vs v4a (fwd_25) vs original, paired, with origin-0 length-mix reweighting.
import os, json, hashlib, numpy as np, pandas as pd
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz', allow_pickle=True)
    return {kk: z[kk] for kk in z.files}
O25, E25 = ld(25,'original'), ld(25,'edited')
O26, E26 = ld(26,'original'), ld(26,'edited')
assert (O25['item_id']==O26['item_id']).all() and (O25['origin']==O26['origin']).all()
assert np.allclose(O25['ql_sum'], O26['ql_sum'])
ids = O26['item_id']; origin = O26['origin']; L = O26['context_length']
md = np.array([int(hashlib.md5(s.encode()).hexdigest(),16)%1000 for s in ids])
conf = md>=500; expl = ~conf
a = O26['abs_y']
def crps(ql, m): return ql[m].sum()/a[m].sum()
def rel(new, ref, m, w=None):
    if w is None: w = np.ones(len(a))
    R = (w[m]*ref['ql_sum'][m]).sum()/(w[m]*a[m]).sum()
    N = (w[m]*new['ql_sum'][m]).sum()/(w[m]*a[m]).sum()
    d = w[m]*(new['ql_sum'][m]-ref['ql_sum'][m]); Rr = d.sum()/(w[m]*a[m]).sum()
    se = np.sqrt(((d-Rr*w[m]*a[m])**2).sum())/ (w[m]*a[m]).sum()
    ms = (w[m]*ref['mase'][m]).sum()/w[m][...].sum(); mn = (w[m]*new['mase'][m]).sum()/w[m].sum()
    dm = new['mase'][m]-ref['mase'][m]
    mse = np.sqrt(np.sum((w[m]*(dm-(w[m]*dm).sum()/w[m].sum()))**2))/w[m].sum()
    return dict(crps_ref=round(R,5), crps_new=round(N,5), crps_pct=round(100*(N/R-1),2), crps_diff_se_pct=round(100*se/R,2),
                mase_pct=round(100*(mn/ms-1),2), mase_se_pct=round(100*mse/ms,2), n=int(m.sum()))
# check split definition against the notes: v4a on CONF with L>=13 should be CRPS -15.98 / MASE -18.4 (n=7082)
m = conf & (L>=13)
print('v4a CONF L>=13 vs orig', rel(E25,O25,m))
for name,E in (('v4a',E25),('v4b',E26)):
    for sub,mm in (('ALL',np.ones(len(a),bool)),('CONF',conf),('EXPL',expl),('CONF L>=13',conf&(L>=13)),('EXPL L>=13',expl&(L>=13))):
        print(name, sub, rel(E,O26,mm))
print('v4b vs v4a, CONF', rel(E26,E25,conf)); print('v4b vs v4a, EXPL', rel(E26,E25,expl))
# origin-0 length-mix reweighting
bins = [(13,20,.31),(21,32,.32),(33,48,.27),(49,60,.10),(61,10**6,.014)]
w = np.zeros(len(a))
for lo,hi,p in bins:
    mb = (L>=lo)&(L<=hi)&conf
    w[mb] = p/mb.sum()
mw = conf&(L>=13)
for name,E in (('v4a',E25),('v4b',E26)):
    print(name,'CONF origin0-mix vs orig', rel(E,O26,mw,w))
print('v4b vs v4a CONF origin0-mix', rel(E26,E25,mw,w))
open('/work/notes.md','a').write("""

## Progress (conversation 7)
- fwd_26: v4b (label-informed distillation a=.5, nu=.1, EXPL 17.3k windows, x.95/.854) vs original on fwd_11 windows (all 18000, both halves): CRPS .11279 (-18.56%, se .0007) MASE -20.1%; v4a was -17.36/-18.7. By ctx: <=20 -18.8, 21-40 -20.8, 41-80 -8.8, >80 -6.6 (n=84). Categories -9..-23 all better.
""")
```