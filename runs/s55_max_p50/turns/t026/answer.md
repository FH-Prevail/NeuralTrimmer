The loss is broad, but the pattern is informative. For windows ending high in their range (zl from 1 to 3, about 65% of windows and about 73% of CRPS loss), the model is about as good as naive or worse, while a drift median would cut MASE by 15–25%. For windows ending low (zl < 0) the model already matches naive and drift would be worse, so a repair should not push everything up. It should boost continuation of recent growth when the series ends high.

Next I'll look at how the model responds to the recent increments themselves. I'll regress the model's 6-step change, and separately the actual 6-step change, on the last eight normalised increments plus the last value's position. This gives a linearised impulse response over lags for the model versus the truth, and shows which part of the recent history triggers the reversal.

```python
def incr_feats(ids, orgs, nlag=8):
    rows=[]
    for iid,k in zip(ids,orgs):
        h_=hist[iid]; c=h_[:len(h_)-int(k)]
        sd_=c.std()
        d = np.diff(c)[::-1][:nlag]/sd_     # d[0] = last increment, d[1] = previous...
        if len(d)<nlag: d = np.concatenate([d, np.full(nlag-len(d), np.nan)])
        rows.append(d)
    return np.array(rows)
D1 = incr_feats(z['item_id'].astype(str), z['origin'])
gg = okk & ~np.isnan(D1).any(axis=1)
X = np.column_stack([np.ones(gg.sum()), zl1[gg], D1[gg]])
for h in [0,5]:
    bm,_,_,_ = np.linalg.lstsq(X, (zfc[gg,h]-zl1[gg]), rcond=None)
    ba,_,_,_ = np.linalg.lstsq(X, (zy[gg,h]-zl1[gg]), rcond=None)
    print(f'horizon {h+1}: coefficients on [const, zl, d1(last incr), d2, ... d8]')
    print('  model :', np.round(bm,2))
    print('  actual:', np.round(ba,2))
print('n windows', gg.sum())
# same for noisy and smooth groups separately at h=6
for nm,g2 in [('noisy R2<.8', gg&(r2lin<0.8)), ('smooth R2>=.9', gg&(r2lin>=0.9))]:
    X2 = np.column_stack([np.ones(g2.sum()), zl1[g2], D1[g2]])
    bm,_,_,_ = np.linalg.lstsq(X2, (zfc[g2,5]-zl1[g2]), rcond=None)
    ba,_,_,_ = np.linalg.lstsq(X2, (zy[g2,5]-zl1[g2]), rcond=None)
    print(nm, 'h=6 model :', np.round(bm,2)); print(nm, 'h=6 actual:', np.round(ba,2))
```