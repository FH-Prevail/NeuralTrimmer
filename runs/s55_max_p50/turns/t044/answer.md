The first diagnosis is already in the original-model summary on 18,000 windows: forecasts are strongly damped relative to the actual trend, and the intervals are too narrow.

| Quantity | Original model | Actual data |
|---|---|---|
| Forecast slope relative to recent slope (median) | 0.26 | 0.98 |
| Median forecast below actual | 71% of windows | |
| Mean median bias | −2.8 scale units | |
| 10–90% coverage | 0.53 | nominal 0.80 |

Next I'll open the saved per-window forecasts and targets from fwd_1. This is offline analysis with no forward-pass budget. I want to see which kinds of windows carry the loss, and how much a series-dependent trend correction could in principle gain. That bounds what a trend-restoring edit inside the network can achieve.

```python
import numpy as np, pandas as pd, json
z = np.load('/work/fwd_1/forecast_original.npz', allow_pickle=True)
print({k:(z[k].shape, z[k].dtype) for k in z.files})
m = json.load(open('/work/fwd_2/meta.json'))
print(type(m), list(m.keys())[:20] if isinstance(m, dict) else len(m))
print({k:(type(v).__name__, (len(v) if hasattr(v,'__len__') else v)) for k,v in m.items()} if isinstance(m, dict) else m[:2])
z3 = np.load('/work/fwd_3/forecast_edited.npz', allow_pickle=True)
print(z3.files)
```