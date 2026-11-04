The file has per-window targets, 9-quantile forecasts, losses and ids. I'll rebuild each window's context from PRACTICE and compute my own slope measures in scale units: recent slope, forecast slope and actual slope. I'll regress forecast slope and actual slope on recent slope, and check the level offset at step 1 to see whether the model anchors on the last value. This also fixes the exploration and confirmation sets: exploration is the 9,000 sampled ids, confirmation is the rest.

```python
EXPL_IDS = set(np.unique(z['item_id']).tolist())
ALL_IDS = set(PRACTICE.item_id.astype(str).tolist())
CONF_IDS = ALL_IDS - EXPL_IDS
print(len(EXPL_IDS), len(CONF_IDS))
hist = {str(i): np.asarray(h, float) for i,h in zip(PRACTICE.item_id, PRACTICE.history)}

def win_feats(npz):
    n = len(npz['item_id'])
    rows=[]
    for i in range(n):
        iid = str(npz['item_id'][i]); k = int(npz['origin'][i])
        h_ = hist[iid]; L=len(h_); ctx = h_[:L-k]
        sc = np.abs(np.diff(ctx)).mean()
        rows.append((len(ctx), sc, ctx[-1], ctx[-6] if len(ctx)>=6 else np.nan, ctx.mean(), ctx.std()))
    return np.array(rows)
F1 = win_feats(z)
Lc, sc, last, c6, cmean, cstd = F1.T
q = z['q'].astype(float); y = z['y']
med = q[:,:,4]  # q0.5 index 4 of the 9 quantiles
ok = sc>0
s_recent = (last-c6)/5/sc
s_fc = (med[:,5]-last)/6/sc
s_act = (y[:,5]-last)/6/sc
print('ok', ok.sum())
for name, m in [('all',ok)] + [(f'len {a}-{b}', ok&(Lc>=a)&(Lc<=b)) for a,b in [(6,10),(11,14),(15,20),(21,30),(31,40),(41,80),(81,300)]]:
    if m.sum()<30: continue
    bf = np.polyfit(s_recent[m], s_fc[m], 1); ba = np.polyfit(s_recent[m], s_act[m], 1)
    print(f'{name:10s} n={m.sum():5d} fc~recent: b={bf[0]:.3f} a={bf[1]:.3f} | act~recent: b={ba[0]:.3f} a={ba[1]:.3f} | med s_fc={np.median(s_fc[m]):.3f} med s_act={np.median(s_act[m]):.3f} med s_recent={np.median(s_recent[m]):.3f}')
# level offset at step 1
off1 = (med[:,0]-last)/sc
print('step1 offset from last (scale units): median', np.nanmedian(off1[ok]), 'mean abs', np.nanmean(np.abs(off1[ok])))
act1 = (y[:,0]-last)/sc
print('actual step1 offset: median', np.nanmedian(act1[ok]))
```