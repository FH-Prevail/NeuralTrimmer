Before designing the probe pass, I need to know how earlier probe requests were submitted, because custom series have to be inlined in the forward-block JSON, which limits how many I can send. I'm checking my earlier request and probe files.

```python
import json
for fn in ['probe1_series.json','cal_req.json','long_req.json']:
    s = open(f'/work/{fn}').read()
    print(fn, len(s)); print(s[:400]); print('...'); print(s[-200:]); print()
z = np.load('/work/probe6.npz', allow_pickle=True)
print({k:(z[k].shape, z[k].dtype) for k in z.files})
for k in ['fwd_4','fwd_13']:
    print(k, sorted(os.listdir(f'/work/{k}')))
```