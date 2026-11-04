The `.npy` files in `best_1` could not be compared in the last block, and `fwd_10` isn't in my notes. In this block I compare `/work/edited` with `best_0` and `best_1` directly, list `fwd_10` and read its metadata, and print the head of the notes.

```python
# Compare /work/edited with best_0/best_1 (.npy), inspect fwd_10 (not in notes), print head of notes
import os, json, numpy as np
def cmp(dirA, dirB):
    out = {}
    for f in sorted(os.listdir(dirA)):
        if f.endswith('.npy') and os.path.exists(os.path.join(dirB, f)):
            a = np.load(os.path.join(dirA, f)); b = np.load(os.path.join(dirB, f))
            out[f] = float(np.abs(a-b).max())
    return out
for d in ['/work/best_0','/work/best_1']:
    print(d, sorted(os.listdir(d)), cmp('/work/edited', d))
for k in [5,6,10]:
    p = f'/work/fwd_{k}'
    print(p, sorted(os.listdir(p)))
    mp = os.path.join(p,'meta.json')
    if os.path.exists(mp):
        m = json.load(open(mp)); print({kk:(vv if not isinstance(vv,(list,dict)) else str(vv)[:200]) for kk,vv in m.items()})
for f in sorted(os.listdir('/work/fwd_10')):
    if f.endswith('.json'):
        print(f, open('/work/fwd_10/'+f).read()[:1500])
txt = open('/work/notes.md').read()
print(len(txt)); print(txt[:200])
print(os.path.getmtime('/work/edited/stacked_xf.19.ff1.weight.npy'), os.path.getmtime('/work/best_1/stacked_xf.19.ff1.weight.npy'), os.path.getmtime('/work/fwd_10'))
print(os.path.getmtime('/work/ingredients_v3.npz'), os.path.getmtime('/work/ingredients_v2.npz'))
```