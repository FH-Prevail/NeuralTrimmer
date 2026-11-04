The inventory shows the data pipeline arrays (X_v6, W_v6, QY_v6, ctxstats_v6, rmso_v6) and the fwd_32 outputs are all still on disk. Next I'm looking at the fwd_32 real paired forecasts (v5 versus original) to see their structure. The questions are whether the gain is spread evenly or concentrated in a few large-scale windows, and whether the best shift strength depends on series scale. This costs no forward passes.

```python
import numpy as np, pandas as pd, json, os, pickle
d = '/work/fwd_32'
print(sorted(os.listdir(d)))
zo = np.load(f'{d}/forecast_original.npz', allow_pickle=True)
ze = np.load(f'{d}/forecast_edited.npz', allow_pickle=True)
for k in zo.files:
    a = zo[k]
    print(k, a.shape, a.dtype)
meta = json.load(open(f'{d}/meta.json')) if os.path.exists(f'{d}/meta.json') else None
print(str(meta)[:600])
W6 = pd.read_pickle('/work/W_v6.pkl')
print(type(W6), getattr(W6,'shape',None))
print(W6.head(3) if hasattr(W6,'head') else list(W6)[:3])
q6 = np.load('/work/QY_v6.npz', allow_pickle=True); print({k:q6[k].shape for k in q6.files})
cs = np.load('/work/ctxstats_v6.npy', allow_pickle=True); print('ctxstats', cs.shape, cs.dtype)
rm = np.load('/work/rmso_v6.npy'); print('rmso', rm.shape)
X6 = np.load('/work/X_v6.npy', mmap_mode='r'); print('X6', X6.shape, X6.dtype)
```