Summary of the inventory:

- **Passes 1–39** are as in my notes.
- **`hold_late_req.json`** is the final confirmation I had prepared. It is the "both" model on 1,100 clean-hold items at origins 8–11, which were never used in any fit.
- **`long_req.json` and `cal_req.json`** were prepared but never run.

Before spending a pass, I want to use the saved per-window forecasts from fwd_32 (lam 0.85), fwd_36 (0.5), fwd_37 (1.2) and fwd_39 (0.7) to see how the best strength differs by origin. The real evaluation windows sit at the very end of each series, so origin 6 is the closest proxy. This run first prints the npz layout and then tries to compute CRPS by origin on the clean-hold set.

```python
# Hypothesis: lam optimum at origin 6 alone (closest to the real eval windows) may be higher than the pooled .65-.7. Inspect npz layout, then compute per-origin CRPS/MASE of lam .5/.7/.85/1.2 on HOLD (md5>=750), L>=13, offline from saved forecasts.
import numpy as np, json, hashlib
for k in [32, 36, 37, 39]:
    for m in ['original', 'edited']:
        p = f'/work/fwd_{k}/forecast_{m}.npz'
        try:
            z = np.load(p, allow_pickle=True)
            print(k, m, {kk: (z[kk].shape, str(z[kk].dtype)) for kk in z.files})
        except Exception as e:
            print(k, m, 'ERR', str(e)[:80])
print(open('/work/fwd_39/summary.json').read()[:600])
try:
    print(type(PRACTICE), PRACTICE.shape, list(PRACTICE.columns))
except Exception as e:
    print('PRACTICE ERR', e)
```