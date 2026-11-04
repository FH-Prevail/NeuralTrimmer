Findings so far:

- `/work/edited` is v3a. It was written right after `ingredients_v3.npz`, and it differs from `best_1` (v2).
- `fwd_10` is the paired forward pass for v3a on the same 18,000 windows as `fwd_6`. It gave CRPS 0.1385 → 0.1177 (−15.0%) and MASE 3.916 → 3.304 (−15.6%). v2 gave −10.1% and −11.2%, so the feedback design is a real step up.

Next I'll:
1. save v3a as `best_2`;
2. append these results to the notes;
3. load the `fwd_10` per-window forecasts, split them into explore and confirm halves with the same md5 rule, and check the keys of the npz.

```python
# Save v3a as best_2, log fwd_10 in notes, load fwd_10 arrays, rebuild helpers (md5 split, CRPS/MASE)
import os, json, shutil, hashlib, numpy as np, pandas as pd
os.makedirs('/work/best_2', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy('/work/edited/'+f, '/work/best_2/'+f)
with open('/work/notes.md','a') as fh:
    fh.write("\n## Progress (conversation 4)\n- fwd_10 = v3a (== /work/edited, saved to /work/best_2) vs original on the same 18000 windows as fwd_6: CRPS .13850->.11766 (-15.0%, se .0006), MASE 3.916->3.304 (-15.6%); coverage10-90 .529->.603; share median below actual .71->.58; fwd slope/recent .24->.78 (actual .99). v2 was -10.1/-11.2 => v3a clearly better.\n")
PRACTICE_ = PRACTICE.copy()
def split_of(i): return 'EXPL' if int(hashlib.md5(str(i).encode()).hexdigest(),16)%1000 < 500 else 'CONF'
PRACTICE_['split'] = PRACTICE_.item_id.map(split_of)
print(PRACTICE_.split.value_counts().to_dict())
z = np.load('/work/fwd_10/forecast_edited.npz', allow_pickle=True)
print({k:(z[k].shape, z[k].dtype) for k in z.files})
zo = np.load('/work/fwd_10/forecast_original.npz', allow_pickle=True)
print({k:(zo[k].shape) for k in zo.files})
s = json.load(open('/work/fwd_10/summary.json'))
print(list(s.keys()))
print(json.dumps(s['breakdown'], indent=None)[:3000])
```