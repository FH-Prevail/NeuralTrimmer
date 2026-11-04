The notes cover everything up to v2, but not the fwd_7 internals pass or the "lam" analysis from my last run. I'll rebuild the kernel state: the split, the fwd_6 paired outputs, the fwd_7 metadata, and the ingredient files. I also need to check whether /work/edited equals /work/best_1.

```python
import numpy as np, pandas as pd, hashlib, json, os, torch
def md5mod(s): return int(hashlib.md5(str(s).encode()).hexdigest(),16)%1000
PRACTICE['h'] = PRACTICE['item_id'].map(md5mod)
PRACTICE['split'] = np.where(PRACTICE['h']<500,'EXPL','CONF')
print(PRACTICE.split.value_counts().to_dict(), PRACTICE.category.value_counts().to_dict())
# is /work/edited identical to best_1 ?
for n in ['stacked_xf.19.ff0.weight','stacked_xf.19.ff1.weight']:
    a=np.load(f'/work/edited/{n}.npy'); b=np.load(f'/work/best_1/{n}.npy')
    print(n, a.shape, 'max|edited-best_1|=', np.abs(a-b).max(), ' vs orig diff norm', float(np.linalg.norm(a-load_original(n).numpy())))
for k in [6,7]:
    print(k, open(f'/work/fwd_{k}/summary.json').read()[:1500])
    print(open(f'/work/fwd_{k}/meta.json').read()[:600] if os.path.exists(f'/work/fwd_{k}/meta.json') else '')
z=np.load('/work/ingredients_v2.npz', allow_pickle=True); print({k:z[k].shape for k in z.files})
f6=np.load('/work/fwd_6/forecast_original.npz', allow_pickle=True); print({k:f6[k].shape for k in f6.files})
```