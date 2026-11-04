Forward pass 26 tested v4b on all 18,000 windows: CRPS -18.56%, MASE -20.1%, better than v4a's -17.36% and -18.7%. Half of those windows come from the exploration items that v4b's decoder was fit on, so I'll recompute the comparison on the confirmation items only. I'll load the saved per-window forecasts of fwd_25 (v4a) and fwd_26 (v4b), split them by the md5 rule, and compute paired CRPS and MASE differences. I'll also record the result in the notes. This tells me whether v4b's gain over v4a survives on untouched items.

```python
# Hypothesis: v4b (label-informed distillation) beats v4a on CONF items (not used in the decoder fit).
import os, json, hashlib, numpy as np, pandas as pd
print(sorted(os.listdir('/work'))[:80])
for k in (25,26):
    print(k, os.listdir(f'/work/fwd_{k}'))
z = np.load('/work/fwd_26/forecast_edited.npz', allow_pickle=True)
print({k: (z[k].shape, z[k].dtype) for k in z.files})
```