v3b-1's structure is now clear. The pair neurons and a rank-1 readout of the MLP hidden state decode a 24-term target: exact window features such as dall6, s5, s10, s32, d1..d3, lev and the original's own change at h=1, 3 and 6, plus volatility, log-length and mean-absolute-diff products. The decoder is a ridge fit on [x_n, h] from only about 8,000 EXPL windows.

Before rebuilding anything I need to know whether decoder variance is really the limit. I'll check the layout of the saved internals (fwd_8, fwd_9, fwd_12), confirm that x_n reproduces the saved MLP hidden activations (which validates the RMSNorm convention), and run a learning-curve test of how well the simple targets dall6 and O6 can be decoded as the training-set size grows.

```python
import json, numpy as np, torch
for k in ['fwd_8','fwd_9','fwd_12']:
    fs = sorted(os.listdir(f'/work/{k}'))
    print(k, [f for f in fs if not f.startswith('resid_') or f in ('resid_19.npy','resid_20.npy')][:12])
    for f in ['resid_19.npy','attn_out_19.npy','mlp_19.npy','resid_20.npy','forecast_q.npy','y.npy']:
        if os.path.exists(f'/work/{k}/{f}'):
            a = np.load(f'/work/{k}/{f}', mmap_mode='r'); print('   ', f, a.shape, a.dtype)
mt12 = json.load(open('/work/fwd_12/meta.json'))
print('fwd_12 keys', list(mt12.keys()), ' first items', mt12['item_id'][:3], mt12['origin'][:6])
# which items are in fwd_12: how many CONF
c12 = np.array([md5flag(s)>=500 for s in mt12['item_id']]); print('fwd_12 CONF fraction', c12.mean(), ' unique items', len(set(mt12['item_id'])))
# verify x_n convention using fwd_8: h = silu(ff0 @ x_n)
g = np.load('/work/fwd_8/resid_19.npy'); a = np.load('/work/fwd_8/attn_out_19.npy'); hh = np.load('/work/fwd_8/mlp_19.npy')
print('shapes resid19', g.shape, 'attn', a.shape, 'mlp', hh.shape)
sc = load_original('stacked_xf.19.pre_ff_ln.scale').numpy()
ff0o = load_original('stacked_xf.19.ff0.weight').numpy()
xs = g + a
rms = np.sqrt((xs.astype(np.float64)**2).mean(-1, keepdims=True) + 1e-6)
for form in ['scale','1+scale']:
    s_ = sc if form=='scale' else 1+sc
    xn = (xs/rms)*s_
    pre = xn @ ff0o.T
    silu = pre/(1+np.exp(-pre))
    print(form, 'max|silu(ff0 xn) - mlp_19| =', np.abs(silu-hh).max(), ' rel', np.abs(silu-hh).max()/np.abs(hh).max())
```