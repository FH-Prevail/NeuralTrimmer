Origin 7 across all 18,379 items agrees with origin 6: CRPS 0.1379 → 0.1122 (−18.7%, se ≈0.5%) and MASE −19.5%, with every category improving (Demographic −11.6%, Finance −20.2%, Industry −16.2%, Macro −18.5%, Micro −18.8%, Other −20.9%). The edit is stable across the proxies for the real evaluation windows.

I'll spend the remaining passes on mechanistic evidence rather than more tuning. I already have an attribution result: MLP19 contributes +1.78 per unit slope to the forecast readout for clean trends but only +0.29 for noisy ones, and MLP1 flips sign (+0.62 clean, −0.74 noisy). The next step is to test whether those components matter causally in the original network by removing their readout-direction contribution and watching the forecasts. The sublayer-norm and tensor naming matter for that, so this run checks them first. It prints the tensor names for layers 1 and 19, the MLP/norm section of ARCHITECTURE.md, and the shape of the saved readout `beta_C6.npy`.

```python
# Hypothesis: none (read architecture details needed to build direction-ablation edits of MLP1/MLP19 correctly).
import numpy as np, re
print([n for n in NAMES if n.startswith('stacked_xf.19.') or n.startswith('stacked_xf.1.')])
print([n for n in NAMES if not n.startswith('stacked_xf.')][:40])
txt = open('/model/ARCHITECTURE.md').read()
print(len(txt))
for kw in ['post_ff_ln', 'pre_ff_ln', 'ff0', 'ff1', 'RMSNorm', 'output_projection_point', 'residual']:
    for mm in list(re.finditer(kw, txt))[:2]:
        s = max(0, mm.start() - 250); print('---', kw, '---'); print(txt[s:mm.start() + 450].replace('\n', ' | ')); break
b = np.load('/work/beta_C6.npy', allow_pickle=True)
print('beta_C6', b.shape, b.dtype, float(np.abs(b).mean()), float(np.linalg.norm(b)))
```