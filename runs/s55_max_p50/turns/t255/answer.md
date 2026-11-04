The feature construction matches the stored rows to 2e-6 on both the x_n and the h parts, and the quantiles and targets are identical. Pass 19 held 4,069 windows but only 2,111 are in the dataset, because the dataset keeps context length at least 13, so I'll apply the same filter. Now I'll append passes 27-31, drop duplicates, and save the extended arrays. I'll also add the md5 value of each item to the window table, so I can define a final hold-out of items with md5 mod 1000 at least 750 that no new decoder is allowed to see.

```python
# Ingest passes 27-31 (L>=13, dedupe) -> X_v6.npy / W_v6.pkl / QY_v6.npz ; add md5 column & holdout flag
newX=[]; newW=[]; newQ=[]; newY=[]
seen = set(zip(W5.item_s, W5.origin.astype(int)))
for k in (27,28,29,30,31):
    meta, Xk, Qk, Yk = load_pass(k)
    ids_k = np.array(meta['item_id']); org_k = np.array(meta['origin']); L_k = np.array(meta['context_length'])
    keep=[]
    for j,(s,o,l) in enumerate(zip(ids_k,org_k,L_k)):
        if l<13 or (s,int(o)) in seen: continue
        seen.add((s,int(o))); keep.append(j)
    keep=np.array(keep,int)
    print('pass',k,'windows',len(ids_k),'new kept',len(keep))
    newX.append(Xk[keep]); newQ.append(Qk[keep]); newY.append(Yk[keep])
    newW.append(pd.DataFrame({'item':ids_k[keep],'origin':org_k[keep].astype(int),'L':L_k[keep].astype(int),'src':k}))
Wn = pd.concat(newW, ignore_index=True)
md5v = lambda s: int(hashlib.md5(s.encode()).hexdigest(),16)%1000
Wn['expl'] = [md5v(s)<500 for s in Wn['item']]
Wn['item_s']=Wn['item']
W6 = pd.concat([W5[['item','origin','L','src','expl','item_s']], Wn[['item','origin','L','src','expl','item_s']]], ignore_index=True)
W6['m'] = [md5v(s) for s in W6['item_s']]
W6['hold'] = W6['m']>=750
X6 = np.concatenate([np.asarray(X5)]+newX, axis=0)
Q6 = np.concatenate([Q5['Q']]+newQ, axis=0); Y6 = np.concatenate([Q5['Y']]+newY, axis=0)
print('X6',X6.shape,'W6',len(W6),'Q6',Q6.shape)
print('by origin:', W6.groupby('origin').size().head(4).to_dict(), ' expl frac', W6.expl.mean().round(3), ' hold frac', W6.hold.mean().round(3))
print('ctx-length hist of W6:', np.histogram(W6.L, bins=[13,21,33,49,61,100,300])[0])
np.save('/work/X_v6.npy', X6); W6.to_pickle('/work/W_v6.pkl'); np.savez('/work/QY_v6.npz', Q=Q6, Y=Y6)
open('/work/notes.md','a').write("""- v4b honest CONF (n=9034, fwd_26): CRPS -17.59% MASE -19.53% (L>=13: -17.03/-19.67; origin-0 length-mix: -16.55/-19.11); v4b vs v4a on CONF -1.03% CRPS (se .11), -1.22% MASE => v4b kept (/work/best_4 = v4b = /work/edited). lam sweep of realized shift: optimum 1.0 at origins 6 and 7 (lam .9: -17.52, 1.1: -17.28); per-h lam optimum 1.0 (h1 .8); oracle clipping of shifts: no gain (<=0.3%) -> tails not an issue. Calibration: needed-minus-applied shift ~ +2 scale units in all bins (up-drift asymmetry, not repairable under flip invariance).
- DATA EXPANSION (conv 7): passes fwd_27..31 = all items of length 19-20,21-25 (origins 6,7), 26-29 (origin 6 and 7 separately), 30-39 (6,7); ingested (dedupe vs W5, L>=13) into X_v6.npy (n,2,2560 = [x_n(1280), mlp_19 hidden(1280)] per flip pass), W_v6.pkl (item,origin,L,src,expl,item_s,m=md5%1000,hold=m>=750), QY_v6.npz (Q original quantiles, Y targets). Feature construction verified vs X_v5 to 2e-6. PLAN: final decoder fit on items with md5<750; HOLD (md5>=750) is the clean test for v4b vs new candidate.
""")
```