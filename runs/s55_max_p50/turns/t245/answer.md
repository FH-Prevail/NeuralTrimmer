The offline diagnostics show the median shift is near its ceiling:
- Shift size: a per-horizon strength of 1.0 is optimal at every horizon except h=1, so the horizon profile is right.
- Clipping: capping extreme shifts changes CRPS by at most 0.3% and MASE not at all, so the tails are not worth fixing.
- Remaining gap: the applied shift sits about 2 scale units below what the data wanted, in every bin. That is the up-drift asymmetry of M4 yearly series. Flip invariance makes the final forecast an odd function of the input, so it cannot be repaired by editing.

What remains is decoder precision: the linear decode from the layer-19 MLP input to the needed shift has R² of about 0.88, and the confirmation gap is 2 points (v4b is -19.6% on exploration items, which it was fit on, and -17.6% on confirmation items). The decoder learning curve has not flattened yet. So the plan is to add more windows from the unused (item, origin) pairs and refit the decoder on exploration and confirmation windows together, keeping a block of items out of the fit as the final test. To reuse the existing pipeline, I'll first inspect the stored files (features, window metadata, decoder objects).

```python
# Inspect stored pipeline artifacts (X_v5, W_v5, QY_v5, dec_v5_full, ingredients_v4b, idx_v4) to rebuild the data pipeline.
import pickle, numpy as np
X5 = np.load('/work/X_v5.npy', mmap_mode='r'); print('X_v5', X5.shape, X5.dtype)
W5 = pickle.load(open('/work/W_v5.pkl','rb')); print('W_v5 type', type(W5))
if isinstance(W5, dict):
    for k,v in W5.items():
        print(' W5[',k,']', type(v), getattr(v,'shape',None) if hasattr(v,'shape') else (len(v) if hasattr(v,'__len__') else v))
elif isinstance(W5,(list,tuple)): print(len(W5), type(W5[0]), (W5[0] if not hasattr(W5[0],'shape') else W5[0].shape))
else:
    print(getattr(W5,'shape',None), getattr(W5,'columns',None))
Q5 = np.load('/work/QY_v5.npz', allow_pickle=True); print('QY_v5', {k:(Q5[k].shape,Q5[k].dtype) for k in Q5.files})
D5 = pickle.load(open('/work/dec_v5_full.pkl','rb')); print('dec_v5_full', type(D5), list(D5.keys()) if isinstance(D5,dict) else None)
I4 = np.load('/work/ingredients_v4b.npz', allow_pickle=True); print('ingredients_v4b', {k:(I4[k].shape,I4[k].dtype) for k in I4.files})
ix = pickle.load(open('/work/idx_v4.pkl','rb')); print('idx_v4', type(ix), (list(ix.keys()) if isinstance(ix,dict) else len(ix)))
print(open('/work/notes.md').read()[-2600:])
```