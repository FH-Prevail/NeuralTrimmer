The evaluation contexts are longer than my windows: 38% of the full histories have more than 32 values (windows: 30%), 20% are in the 27–32 bucket (windows: 6.7%), and 10.5% have 49–64 values (windows: 2.4%). So the edit must work well for two-patch contexts, and my window-based scores should be post-stratified to the evaluation length mix. First I'll set the dose for the mixed feature z = osl + 0.4·d3 with a metric-aligned grid on the original forecasts: choose on half A, confirm on half B, and also report the post-stratified score.

```python
import numpy as np
z_raw = osl6 + 0.4*d3_raw
edges6 = [0,13,17,20,26,32,48,64,10**6]
bk = np.digitize(W6.L.values, edges6[1:-1], right=False)          # bucket index 0..7 (approx; edges as histogram)
# histogram-style buckets: [0,13),[13,17),[17,20),[20,26),[26,32),[32,48),[48,64),[64,inf)  -> use np.searchsorted on edges
bk = np.searchsorted(np.array(edges6[1:]), W6.L.values, side='right')
share_full = np.histogram(Lfull, bins=edges6)[0]/len(Lfull)
def strat_score(Qb, mask):
    # post-stratified CRPS/MASE: weight windows so bucket shares match full-history shares
    tot_c=0; tot_m=0; wsum=0
    for b in range(8):
        mk = mask & (bk==b) & (sc6>0)
        if mk.sum()<30 or share_full[b]==0: continue
        c,m = score(Y6,Qb,sc6,mk)
        tot_c += share_full[b]*c; tot_m += share_full[b]*m; wsum += share_full[b]
    return tot_c/wsum, tot_m/wsum
print('stratified base ORIGINAL (half A, half B):', np.round(strat_score(Qo6,inA6),4), np.round(strat_score(Qo6,inB6),4))
def addz(Qb,c,feat): return Qb + c*np.arange(1,7)[None,:,None]*feat[:,None,None]
rows=[]
for c in (0.4,0.5,0.6,0.7,0.8,0.9):
    a = score(Y6,addz(Qo6,c,z_raw),sc6,inA6); b_ = score(Y6,addz(Qo6,c,z_raw),sc6,inB6); s_ = strat_score(addz(Qo6,c,z_raw),inB6)
    rows.append((c,*np.round(a,4),*np.round(b_,4),*np.round(s_,4)))
print('c | half A CRPS MASE | half B CRPS MASE | stratified half B CRPS MASE')
for r in rows: print(r)
```