The code matches the architecture notes, and I noticed a few things that matter for yearly series:

- The global standardisation uses mean and std over the whole padded vector, but patch RevIN afterwards undoes it, so it should be close to a no-op.
- Series of up to 32 values form a single real token, so attention just passes that token's value projection through.
- The quantile outputs are the quantile head's spread around its own median, added to the point head's median.

Next I'll look at the practice data and the provided stats. I'll also create the notes file and set up a reproducible split of series into an exploration half and a confirmation half, based on a hash of item_id. The confirmation half stays untouched until the end.

```python
import numpy as np, pandas as pd, json, hashlib, os, time
print(open('/practice/stats.json').read()[:3000])
print(PRACTICE.shape, PRACTICE.columns.tolist())
print(PRACTICE.category.value_counts())
print(PRACTICE.length.describe())
print(PRACTICE.head(3)[['item_id','category','length']])
# split by hash of item_id
def h(s): return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 1000
PRACTICE['hh'] = PRACTICE.item_id.map(h)
EXPL = PRACTICE[PRACTICE.hh < 500].item_id.tolist()
CONF = PRACTICE[PRACTICE.hh >= 500].item_id.tolist()
print(len(EXPL), len(CONF))
os.makedirs('/work', exist_ok=True)
if not os.path.exists('/work/notes.md'):
    open('/work/notes.md','w').write("# Notes (TimesFM 2.5 yearly repair)\n\n- split: md5(item_id)%1000 <500 -> EXPL, >=500 -> CONF (keep CONF untouched until confirmation)\n")
print(os.listdir('/work'), len(NAMES))
```