Series-specific calibration adds almost nothing beyond a global per-horizon scale (-2.0% against -1.8%). The fan is simply too narrow, and fixing that would be a width knob, so I'm dropping it.

The better lever is variance in the decoders themselves. v3b-1 shows a gap between EXPL (fit) and CONF (held-out) of about 1.4 CRPS points, and my notes say decode noise eats most of the exact-feature ceiling. The decoders were fitted on only about 4,000 windows of 2,560 features, while I have 37 forward passes and each internals pass gives up to 4,096 new windows. First I need to recover the exact pipeline, which the kernel restart wiped. I'll inspect the saved ingredient files and the structure of the v3b-1 edit, so I can rebuild and verify the construction formulas before refitting with much more data.

```python
import numpy as np, json, os
for f in ['ingredients_v2.npz','ingredients_v3.npz','ingredients_v3b1.npz']:
    z = np.load('/work/'+f, allow_pickle=True)
    print(f, {k:(z[k].shape if hasattr(z[k],'shape') else type(z[k])) for k in z.files})
for k in ['fwd_8','fwd_9','fwd_12','fwd_7']:
    mt = json.load(open(f'/work/{k}/meta.json'))
    print(k, {a:(b if not isinstance(b,(list,dict)) else (type(b).__name__, len(b))) for a,b in mt.items()})
print(open('/work/expl_blocks.json').read()[:300])
w0 = load_original('stacked_xf.19.ff1.weight').numpy(); w1 = load('stacked_xf.19.ff1.weight').numpy()
dW = w1-w0
u,s,vt = np.linalg.svd(dW, full_matrices=False)
print('SVD of ff1 edit (top 6 singular values):', np.round(s[:6],3), ' rel to ||W0||:', np.round(s[:6]/np.linalg.norm(w0),3))
v0 = load_original('stacked_xf.19.ff0.weight').numpy(); v1 = load('stacked_xf.19.ff0.weight').numpy()
rows = np.where(np.abs(v1-v0).sum(1)>0)[0]; cols = np.where(np.abs(dW).sum(0)>0)[0]
print('ff0 rows changed:', rows, ' ff1 cols changed (count):', len(cols), ' pair cols present:', [c in cols for c in (984,316)])
print('NAMES with ff:', [n for n in NAMES if 'stacked_xf.19' in n])
```