The recomputed CRPS matches exactly (`ql_sum` to 1e-11, 0.13850 → 0.11497), so my metric code is right. Pathology check:

- **Shifts:** the 99th percentile of the 6-step median shift is 2.6 context-σ and the maximum is 4.3σ. That is large, but bounded.
- **Worst cases:** the 20 worst windows account for only 0.6% of the original loss, and 67% of windows improve.
- **Weight concentration:** CRPS weight is moderately spread: the top 20% of windows by σ carry 52% of the weight, and the top 1% by |y| carry 3.5%.

I now start rebuilding the pipeline to test whether a decoder trained on more data helps. First I list what the older internals passes (2, 7, 12) contain and load meta for all passes. Then I verify the `x_n` formula against the saved `mlp_19` on a few windows. That check is a single matrix product on recorded activations, not a model run.

```python
import numpy as np, json, os, torch
for k in (2,7,12):
    d=f'/work/fwd_{k}'; fl=sorted(os.listdir(d)); print(k, len(fl), [f for f in fl if ('19' in f or '20' in f or f.endswith('json') or f in('y.npy','forecast_q.npy'))][:14])
    m=json.load(open(d+'/meta.json')); print('   meta keys',list(m.keys()), 'n',len(m['item_id']), 'origins',sorted(set(m['origin'])), 'ctx min/med/max', min(m['context_length']), int(np.median(m['context_length'])), max(m['context_length']))
# verify x_n formula against saved mlp_19 on 64 windows of fwd_17
d='/work/fwd_17'
r19=np.load(d+'/resid_19.npy', mmap_mode='r')[:64].astype(np.float64)
a19=np.load(d+'/attn_out_19.npy', mmap_mode='r')[:64].astype(np.float64)
m19=np.load(d+'/mlp_19.npy', mmap_mode='r')[:64].astype(np.float64)
print(r19.shape, m19.shape)
sc=load('stacked_xf.19.pre_ff_ln.scale').double().numpy(); W0=load_original('stacked_xf.19.ff0.weight').double().numpy()
z=r19+a19
nrm=z/np.sqrt((z**2).mean(-1,keepdims=True)+1e-6)
silu=lambda t: t/(1+np.exp(-t))
for nm,xn in (('scale',nrm*sc),('1+scale',nrm*(1+sc))):
    h=silu(xn@W0.T); print(nm,'max|h-mlp19|',np.abs(h-m19).max())
print('scale stats', sc.mean(), sc.std(), sc.min(), sc.max())
```