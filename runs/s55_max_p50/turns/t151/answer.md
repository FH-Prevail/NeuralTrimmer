The repair holds on the untouched half. On L ≥ 13 confirm windows, v3b-1 improves on v3a from 0.1157 to 0.1128 in CRPS (paired difference −0.0029, SE 0.0005) and by 0.099 ± 0.011 in MASE. The explore half gains more (−4.2%), as expected since its items were used for decoding. The L < 13 windows never occur in the real evaluation (every history has ≥ 13 values), so I'm ignoring them.

One weakness remains. For contexts longer than 80 the edit hurts, and v3b-1 more than v3a (MASE 5.12 → 6.51 → 7.21; CRPS 0.0740 → 0.0798 → 0.0825). These are rare in practice (about 1.2% of windows), but the hidden series may include longer ones, and the decode was trained on few long contexts. I'll check how many long practice series exist before collecting long-context internals.

```python
# How many practice items are long? Plan an internals pass on long-context windows (decode training/testing for long series)
lens = PRACTICE_.history.map(len).values
for thr in [40, 60, 80, 90, 100, 150, 200]:
    print(f'len>={thr}: {int((lens>=thr).sum())} items ({(lens>=thr).mean()*100:.1f}%)')
print('length quantiles', np.quantile(lens,[.5,.75,.9,.95,.99]).round(0), 'max', lens.max())
longi = PRACTICE_[(lens>=88)]
print('items len>=88:', len(longi), longi.split.value_counts().to_dict())
# also how are the L>=13 decode windows distributed (D) by length bin
print(pd.cut(D.L[okw], [12,20,32,40,60,80,300]).value_counts().sort_index().to_dict())
```