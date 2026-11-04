The fwd_11 file holds per-window quantile forecasts, targets, `ql_sum` and `mase`, which is enough for a pathology check. In one pass I will:

- Recompute the CRPS from `q` and `y` to confirm I have the metric definition right.
- Express the edit's median shift in units of each window's context standard deviation, to see its distribution and its extremes.
- Measure how concentrated the CRPS denominator is, since the metric weights windows by raw scale.
- List the windows where the edit hurt most.

```python
import numpy as np, pandas as pd, json, hashlib
P = PRACTICE.set_index('item_id')
H = {i: np.asarray(h, dtype=np.float64) for i,h in zip(PRACTICE.item_id, PRACTICE.history)}
def is_expl(i): return int(hashlib.md5(str(i).encode()).hexdigest(),16)%1000 < 500
ids=fe['item_id']; org=fe['origin']; L=fe['context_length']; yk=fe['y']; qe=fe['q'].astype(np.float64); qo=fo['q'].astype(np.float64)
qs=np.arange(1,10)/10
def qloss(q,y):
    d=y[:,:,None]-q
    ind=(d<=0).astype(float)
    return (2*np.abs(d*(ind-qs[None,None,:]))).mean(2).sum(1)   # sum over h of mean over q
lo=qloss(qo,yk); le=qloss(qe,yk)
print('recomputed ql_sum vs saved (orig):', np.abs(lo-fo['ql_sum']).max(), ' edited:', np.abs(le-fe['ql_sum']).max())
absy=np.abs(yk).sum(1)
print('CRPS orig %.5f edited %.5f'%(lo.sum()/absy.sum(), le.sum()/absy.sum()))
# context stats
mu=np.zeros(len(ids)); sd=np.zeros(len(ids)); last=np.zeros(len(ids))
for k,(i,o) in enumerate(zip(ids,org)):
    h=H[i]; c=h[:len(h)-o]
    mu[k]=c.mean(); sd[k]=c.std(); last[k]=c[-1]
print('ctx len check', (np.array([len(H[i])-o for i,o in zip(ids,org)])==L).mean())
shift=(qe[:,:,4]-qo[:,:,4])/np.maximum(sd,1e-9)[:,None]
print('median shift / sigma_ctx percentiles per h (1,5,50,95,99,max abs):')
for h in range(6):
    s=shift[:,h]; print(h+1, np.percentile(s,[1,5,50,95,99]).round(3), np.abs(s).max().round(2))
# concentration of CRPS weight
for name,w in (('abs_y',absy),('sd',sd)):
    o=np.argsort(-w); cs=np.cumsum(w[o])/w.sum()
    print(name,'share top 1%%: %.3f top 5%%: %.3f top 20%%: %.3f'%(cs[int(.01*len(w))],cs[int(.05*len(w))],cs[int(.2*len(w))]))
# worst windows: edited loss minus original loss relative to absy
dl=(le-lo)
o=np.argsort(-dl)[:8]
print('worst increases (item, origin, L, sd/|last|, dl/sum|y|total*1e4):')
for k in o: print(ids[k],org[k],L[k], round(sd[k]/abs(last[k]),3), round(dl[k]/absy.sum()*1e4,2), 'shift6/sd',round(shift[k,5],2))
print('sum of top 20 worst increase share of total orig CRPS loss: %.4f'%(np.sort(dl)[-20:].sum()/lo.sum()))
print('windows better %.3f worse %.3f'%((dl<0).mean(), (dl>0).mean()))
```