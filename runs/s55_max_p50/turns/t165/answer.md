I'll keep v3c's weights in /work/failed_v3c for later autopsy, and restore best_3 into /work/edited with save_edit, checking that the restored tensors match the files exactly. I'll also look at what the saved forecast files contain.

```python
import shutil, numpy as np, torch, os
os.makedirs('/work/failed_v3c', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy('/work/edited/'+f, '/work/failed_v3c/'+f)
for nm in ['stacked_xf.19.ff0.weight','stacked_xf.19.ff1.weight']:
    w = np.load(f'/work/best_3/{nm}.npy')
    save_edit(nm, torch.tensor(w, dtype=torch.float32))
    cur = load(nm).numpy()
    print(nm, w.shape, 'max|diff| vs best_3:', np.abs(cur-w).max())
print(edited())
z = np.load('/work/fwd_11/forecast_edited.npz', allow_pickle=True)
print({k:(z[k].shape, z[k].dtype) for k in z.files})
z13 = np.load('/work/fwd_13/forecast_edited.npz', allow_pickle=True)
print({k:(z13[k].shape) for k in z13.files})
print(open('/work/fwd_11/summary.json').read()[:600])
```