The probe ran and saved both models' forecasts. I'm analysing them now: finite-value checks for the edge cases, and for each family the 6-step median change from the last value (raw units and units of the series' mean abs change) for original versus edited. The true expected continuation is known for the generated families.

```python
P = json.load(open('/work/probe8_series.json')); tg = P['tags']; ser = [np.array(v,float) for v in P['series']]
po = np.load('/work/fwd_33/probe_original.npy'); pe = np.load('/work/fwd_33/probe_edited.npy')
print(po.shape, pe.shape, 'finite:', np.isfinite(po).all(), np.isfinite(pe).all())
rows=[]
for i,(t,v) in enumerate(zip(tg,ser)):
    s = np.abs(np.diff(v)).mean(); last = v[-1]
    co = (po[i,5,4]-last); ce = (pe[i,5,4]-last)
    rows.append((t, len(v), s, co, ce))
print(f"{'tag':14s} {'n':>4s} {'mean|d|':>10s} {'orig chg6':>11s} {'edit chg6':>11s} | in |d| units: orig  edit | width orig/edit(q.9-q.1,h6)")
for i,(t,n,s,co,ce) in enumerate(rows):
    wo = po[i,5,8]-po[i,5,0]; we = pe[i,5,8]-pe[i,5,0]
    print(f"{t:14s} {n:4d} {s:10.4g} {co:11.4g} {ce:11.4g} | {co/s:6.2f} {ce/s:6.2f} | {wo/s:6.2f} {we/s:6.2f}")
def fam(prefix): return [i for i,t in enumerate(tg) if t.startswith(prefix)]
print('--- family means of 6-step median change (raw units); truth for rwd families = +6.0 (mu=1/step); ar1/rw0 truth ~0 (ar1 mean reverts to 100)')
for pre in ['rwd25','rwd40','ar1','rw0']:
    ii = fam(pre); print(pre, 'orig', np.round(np.mean([rows[i][3] for i in ii]),2), 'edit', np.round(np.mean([rows[i][4] for i in ii]),2),
                         ' context drift*6 mean', np.round(np.mean([(ser[i][-1]-ser[i][0])/(len(ser[i])-1)*6 for i in ii]),2))
```