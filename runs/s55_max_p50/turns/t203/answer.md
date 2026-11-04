The best edit, v3b-1, is on disk and fwd_17 and fwd_18 are mixed EXPL/CONF internals from the original model. The decode targets don't depend on future values, only on the context and on the model's own forecast. So I can also run the EXPL series at origin 0, their full histories, which is the actual evaluation distribution, through the internals tool with `"series"` mode. Before I plan that, I need to recover what the kernel lost. I'll look at the saved ingredient files (target names and shapes) and at the earlier probe and request files so I can reuse their formats.

```python
import numpy as np, json, os
for fn in ('ingredients_v3.npz','ingredients_v3b1.npz'):
    z=np.load('/work/'+fn, allow_pickle=True)
    print(fn)
    for k in z.files:
        a=z[k]; print('  ',k,a.shape,a.dtype, (a if a.size<=30 else ''))
for d in ('fwd_4','fwd_5','fwd_12','fwd_13','failed_v3c'):
    p='/work/'+d
    print(d, sorted(os.listdir(p))[:25])
for f in ('cal_req.json','long_req.json'):
    print(f, open('/work/'+f).read()[:400])
pj=json.load(open('/work/probe1_series.json')); print(type(pj), (list(pj.keys())[:10] if isinstance(pj,dict) else len(pj)))
z=np.load('/work/probe6.npz',allow_pickle=True); print('probe6', {k:z[k].shape for k in z.files})
print(open('/work/notes.md').read()[-1500:])
```