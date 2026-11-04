The metadata has item ids, origins, categories and context lengths. Now I'll check that these items lie in the exploration set and build the per-window variables from the contexts. Then I'll fit ridge probes at every layer, with a train/test split by item so the same series never appears on both sides: one probe for the input's recent normalised slope and one for the model's normalised forecast slope. I'll load each layer's residual one at a time to keep memory low.

```python
ids2 = np.array(meta['item_id']).astype(str); org2 = np.array(meta['origin']); len2 = np.array(meta['context_length'])
print('ids in EXPL:', np.mean([i in EXPL_IDS for i in ids2]), ' unique items', len(set(ids2)))
q2 = np.load(d2+'forecast_q.npy').astype(float); y2 = np.load(d2+'y.npy').astype(float)
print(q2.shape, y2.shape)
def feats_from(ids, orgs):
    rows=[]
    for iid,k in zip(ids,orgs):
        h_=hist[iid]; c=h_[:len(h_)-int(k)]
        sc_=np.abs(np.diff(c)).mean(); mu_=c.mean(); sd_=c.std(ddof=0)
        # torch.std in the pipeline is unbiased, but RevIN running sigma is population std over real values: use population here
        rows.append((len(c), sc_, mu_, sd_, c[-1], c[-2], c[-3], c[-6] if len(c)>=6 else np.nan, c[0]))
    return np.array(rows)
F2 = feats_from(ids2, org2)
L2, sc2, mu2, sd2_, l1, l2_, l3, l6, c0 = F2.T
ok2 = (sd2_>0)&(sc2>0)&(L2>=13)
zl2 = (l1-mu2)/sd2_
zrec2 = (l1-l6)/5/sd2_
med2 = q2[:,:,4]
zfc2 = (med2-mu2[:,None])/sd2_[:,None]
zy2 = (y2-mu2[:,None])/sd2_[:,None]
T = (zfc2[:,5]-zl2)/6          # model normalised forecast slope
A = (zy2[:,5]-zl2)/6           # actual normalised slope
print('n ok', ok2.sum(), ' T median', np.median(T[ok2]), ' A median', np.median(A[ok2]))
# split by item: half of the items train, other half test
uniq = np.unique(ids2); rng = np.random.default_rng(0); trn_items = set(rng.choice(uniq, len(uniq)//2, replace=False))
is_tr = np.array([i in trn_items for i in ids2])
print('train/test windows', (is_tr&ok2).sum(), (~is_tr&ok2).sum())
```