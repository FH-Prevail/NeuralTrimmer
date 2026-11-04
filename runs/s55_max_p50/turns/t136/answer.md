The v3a construction is now fully recovered:

- `rho_edit = 0.65·(1.8·rho_d − rho_O)`, exactly.
- `omega_edit = omega_unit/(6·0.88)`, and `omega_unit = (rms_ref/s19)·dnat`.
- The decoded scalar is `z = rho·x_n`, with `x_n = RMSNorm(a)·pre_ff_ln.scale` and `a = resid_19 + attn_out_19`. It targets `T·rms_o/rms_ref`, so the effect after `post_ff_ln` is `dnat·T/(6·0.88)` in the final residual stream.

A new design therefore only needs a new decode vector `rho` for a new composite target T*, with the same output pattern `omega`. Next I'll load the stored internals (shapes, flips, windows per split) and build x_n and `rms_o` for them, so decode experiments can run offline.

```python
# Load stored internals (fwd_2/7/8/9): shapes, split membership; build x_n and rms_o for later decode work
import numpy as np, json, torch
def load_pass(k, need_mlp=True):
    p=f'/work/fwd_{k}'
    meta=json.load(open(p+'/meta.json'))
    d={'k':k,'meta':meta}
    for nm in ['resid_19','attn_out_19','resid_20','forecast_q','y']+(['mlp_19'] if need_mlp else []):
        f=f'{p}/{nm}.npy'
        if os.path.exists(f): d[nm]=np.load(f, mmap_mode='r')
    return d
P = {k: load_pass(k) for k in [2,7,8,9]}
# fwd_2 stores all layers: its mlp_19/resid_19 etc. exist with same names
for k,d in P.items():
    print(k, {nm:(d[nm].shape, d[nm].dtype) for nm in d if nm not in ('k','meta')}, 'n meta', len(d['meta']['item_id']))
    sp = pd.Series([split_of(i) for i in d['meta']['item_id']]).value_counts().to_dict()
    L = np.array(d['meta']['context_length']); og=np.array(d['meta']['origin'])
    print('   split', sp, ' L range', L.min(), L.max(), ' median', np.median(L), ' origins', np.unique(og))
```