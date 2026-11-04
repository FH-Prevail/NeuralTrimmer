Plan, from what I now know about the remaining headroom:

- The median-shift repair is close to saturated. It sits near the ceiling of linear features, and the notes put a better decoder (more data) at roughly +0.5% CRPS. A length-gating or second-profile refinement might add about 1%.
- Replacing the decoder is the only thing that needs a rebuilt pipeline, since the code from earlier conversations is gone. Before investing, I'll check the current edit's worst cases on the 18,000 paired windows (fwd_11) for pathologies, and see how the CRPS weight is distributed (the metric weights windows by raw scale).
- Then I'll rebuild the data tables (contexts, targets, original forecasts, `x_n`, `h`) from the saved internals passes 8, 9, 17 and 18.

First a quick diagnostic on fwd_11, plus the tensor names I need for `x_n`.

```python
import numpy as np, pandas as pd, json, hashlib, os
print([n for n in NAMES if n.startswith('stacked_xf.19') or n.startswith('stacked_xf.0.')][:40])
fe=np.load('/work/fwd_11/forecast_edited.npz', allow_pickle=True); fo=np.load('/work/fwd_11/forecast_original.npz', allow_pickle=True)
print(fe.files); print({k:(fe[k].shape, fe[k].dtype) for k in fe.files})
</br>
```