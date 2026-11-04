Because the item set is fixed across origins and the cross-sectional population shifts with origin, this table can't separate time from series length. The sharp break between origin 6 (-15.1%) and origin 7 (-10.0%) on nearly identical windows is suspicious, because origin 6's last target is the final training value, y_T. That would be an artifact tied to the train/test boundary and not a regime that carries over to the evaluation slice. I'll check it directly. For every practice series with at least 30 values I'll compute the last 12 year-on-year changes, normalized by the series' typical absolute change, and average them by position from the end. If the final change is systematically special, the origin-6 windows are inflated.

```python
rows = []
for s,hs in hist.items():
    hs = np.asarray(hs, float)
    if len(hs) < 30: continue
    d = np.diff(hs)
    sc_ = np.abs(d[:-12]).mean() if len(d) > 20 else np.abs(d).mean()
    if sc_ == 0: continue
    rows.append(d[-12:][::-1]/sc_)       # position 1 = last change (y_T - y_{T-1})
A = np.array(rows)
print('n series', len(A))
print('position from end (1 = last diff):', list(range(1,13)))
print('mean signed normalized diff:', np.round(np.mean(np.clip(A,-10,10),0),3))
print('median signed normalized diff:', np.round(np.median(A,0),3))
print('mean |diff|:', np.round(np.mean(np.clip(np.abs(A),0,10),0),3))
print('share of up-moves:', np.round((A>0).mean(0),3))
# same by series length group
for a,b in [(30,40),(41,55),(56,300)]:
    sel_ = [len(np.asarray(hs))>=a and len(np.asarray(hs))<=b for hs in hist.values()]
rowsL = []
for s,hs in hist.items():
    hs = np.asarray(hs, float)
    if len(hs) < 30: continue
    d = np.diff(hs); sc_ = np.abs(d[:-12]).mean() if len(d) > 20 else np.abs(d).mean()
    if sc_==0: continue
    rowsL.append((len(hs), d[-12:][::-1]/sc_))
Ls = np.array([r[0] for r in rowsL]); AA = np.array([r[1] for r in rowsL])
for a,b in [(30,40),(41,55),(56,300)]:
    m = (Ls>=a)&(Ls<=b)
    print(f'len {a}-{b} n={m.sum()}: median diff by position', np.round(np.median(AA[m],0),3), ' share up', np.round((AA[m]>0).mean(0),2))
```