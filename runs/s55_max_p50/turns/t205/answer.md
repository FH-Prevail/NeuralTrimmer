That run failed on a stray HTML tag I left at the end of the block; nothing executed. Same diagnostic again, cleanly: the layer-19 tensor names and the structure of the saved fwd_11 forecast files.

```python
import numpy as np, pandas as pd, json, hashlib, os
print([n for n in NAMES if n.startswith('stacked_xf.19')])
fe=np.load('/work/fwd_11/forecast_edited.npz', allow_pickle=True); fo=np.load('/work/fwd_11/forecast_original.npz', allow_pickle=True)
print({k:(fe[k].shape, fe[k].dtype) for k in fe.files})
print(json.load(open('/work/fwd_11/summary.json')).keys())
```