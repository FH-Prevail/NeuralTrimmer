The learning curve is still rising: CONF R² for the needed-correction decode goes 0.77 → 0.81 → 0.83 as the training set grows from 500 to ~4,000 windows, roughly +0.02 per doubling. More EXPL internals are therefore worth a few forward passes. I'll draw four disjoint blocks of 1,024 EXPL items (length ≥ 16, so all four origins 6–9 are valid), which gives 4,096 EXPL windows per pass, and save them to disk. I'll print block 1 so I can paste it into the first internals request.

```python
import numpy as np, json
rng=np.random.default_rng(123)
E=PRACTICE[(PRACTICE.split=='EXPL')&(PRACTICE.length>=16)].item_id.astype(str).values
perm=rng.permutation(E); blocks=[sorted(perm[i*1024:(i+1)*1024].tolist(), key=lambda s:int(s)) for i in range(4)]
json.dump(blocks,open('/work/expl_blocks.json','w'))
print(len(E),[len(b) for b in blocks], 'overlap with fwd_2 items:',len(set(blocks[0])&set(ids2)))
print(json.dumps(blocks[0],separators=(',',':')))
```