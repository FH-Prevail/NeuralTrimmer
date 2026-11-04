v3c is a clear failure. On the same 18,000 windows it is worse than the original (CRPS +23.6%, MASE +27%), and the forecast slope is -0.31, against +0.78 for v3a, so the offline simulation was wrong for it. Its added MLP output was far larger than the natural one (rms(Delta)/rms_ref median 9.4, per-horizon directions 2-4x the natural-pattern norm), so the heads were driven off the natural manifold. That is the same mistake as in v1 (a minimum-norm direction leaving the natural subspace).

First I'll protect the progress: restore best_3 (v3b-1, confirmed -17%) into /work/edited and check which files best_3 contains.

```python
import os, glob, numpy as np, torch
print(sorted(os.listdir('/work/best_3')))
print(sorted(os.listdir('/work/edited')))
for d in ['best_0','best_1','best_2','best_3']:
    print(d, sorted(os.listdir('/work/'+d)))
```