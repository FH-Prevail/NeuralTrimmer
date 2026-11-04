best_3 (v3b-1) is back in /work/edited, and the tensors match the files exactly.

Next I'll diagnose offline, with no forward pass spent. Using the saved per-window forecasts of the original (fwd_11), v3a (fwd_10), v3b-1 (fwd_11) and the failed v3c (fwd_13), I'll recompute CRPS and MASE and split them by CONF vs EXPL items, context-length bins, category and horizon. I'll also reweight the windows to the context-length distribution that origin-0 evaluation windows will have (full history length), since my practice windows are 6 to 7 values shorter. This shows where the confirmed edit gains, where it hurts, and what an honest expected gain on the final evaluation looks like.

```python
import numpy as np, pandas as pd, hashlib, json
QS = np.arange(1,10)/10
def lf(k, which):
    z = np.load(f'/work/fwd_{k}/forecast_{which}.npz', allow_pickle=True)
    return {a: z[a] for a in z.files}
D = {'orig': lf(11,'original'), 'v3a': lf(10,'edited'), 'v3b1': lf(11,'edited'), 'v3c': lf(13,'edited')}
base = D['orig']
for nm in D:
    assert (D[nm]['item_id']==base['item_id']).all() and (D[nm]['origin']==base['origin']).all()
ids = base['item_id']; org = base['origin']; ctx = base['context_length']; cat = base['category']; y = base['y']
def md5flag(s): return int(hashlib.md5(s.encode()).hexdigest(),16)%1000
h = np.array([md5flag(s) for s in ids]); CONF = h>=500
eb = json.load(open('/work/expl_blocks.json'))
flat = []
def walk(o):
    if isinstance(o,(list,tuple)):
        for t in o: walk(t)
    elif isinstance(o,dict):
        for t in o.values(): walk(t)
    elif isinstance(o,str): flat.append(o)
walk(eb); S=set(flat)
print('expl_blocks items', len(S), 'flag says CONF for', sum(md5flag(s)>=500 for s in S), 'of those')
# metric functions
def ql_win(q, y):   # per-window sum over years of mean over quantiles of 2|(y-f)(1{y<=f}-q)|
    yy = y[:,:,None]; ind = (yy<=q).astype(float)
    return (2*np.abs((yy-q)*(ind-QS[None,None,:]))).mean(2).sum(1)
print('check ql vs file', np.abs(ql_win(base['q'].astype(float), y)-base['ql_sum']).max(), base['ql_sum'][:3], ql_win(base['q'].astype(float), y)[:3])
def crps(nm, m): return D[nm]['ql_sum'][m].sum()/D[nm]['abs_y'][m].sum()
def mase(nm, m): return D[nm]['mase'][m].mean()
allm = np.ones(len(ids),bool)
print('overall crps', {nm: round(crps(nm,allm),5) for nm in D}, 'mase', {nm: round(mase(nm,allm),4) for nm in D})
for lab,m in [('CONF',CONF),('EXPL',~CONF),('CONF ctx>=13',CONF&(ctx>=13)),('ALL ctx>=13',ctx>=13)]:
    print(lab, m.sum(), 'crps', {nm: round(crps(nm,m),5) for nm in D}, 'mase', {nm: round(mase(nm,m),3) for nm in D})
    print('    rel vs orig: crps', {nm: round(100*(crps(nm,m)/crps('orig',m)-1),2) for nm in D if nm!='orig'}, 'mase', {nm: round(100*(mase(nm,m)/mase('orig',m)-1),2) for nm in D if nm!='orig'})
```