Passes 27-31 add 18,480 windows. Before merging them with the stored dataset, I'll verify that my feature construction reproduces the stored `X_v5` rows exactly. The rows are x_n = RMSNorm(resid_19 + attn_out_19) × pre_ff_ln.scale in the first 1,280 columns and the MLP hidden `mlp_19` in the last 1,280. I'll check this on pass 19, which is already in the dataset. If it matches, I'll append the five new passes, drop windows already present (same item and origin, since forecasts are deterministic), and save the extended arrays as `X_v6`, `W_v6` and `QY_v6`.

```python
# Verify feature construction on fwd_19 vs X_v5, then ingest passes 27-31 (dedupe on (item,origin)) -> X_v6/W_v6/QY_v6.
import torch
scale_ln = load_original('stacked_xf.19.pre_ff_ln.scale').numpy().astype(np.float32)
print('pre_ff_ln.scale', scale_ln.shape, float(scale_ln.mean()))
def load_pass(k):
    d = f'/work/fwd_{k}'
    meta = json.load(open(f'{d}/meta.json'))
    r19 = np.load(f'{d}/resid_19.npy'); ao = np.load(f'{d}/attn_out_19.npy'); hh = np.load(f'{d}/mlp_19.npy')
    Q = np.load(f'{d}/forecast_q.npy'); Y = np.load(f'{d}/y.npy')
    x = (r19+ao).astype(np.float32)
    rms = np.sqrt((x.astype(np.float64)**2).mean(-1, keepdims=True)+1e-6).astype(np.float32)
    xn = x/rms*scale_ln
    X = np.concatenate([xn, hh.astype(np.float32)], axis=-1)       # (n,2,2560)
    return meta, X, Q, Y
meta19, Xn19, Q19, Y19 = load_pass(19)
print('meta keys', list(meta19.keys()))
ids19 = np.array(meta19['item_id']); org19 = np.array(meta19['origin'])
# locate fwd_19 rows in W5
sub = W5[W5.src==19]
print('n W5 src19', len(sub), ' n pass19', len(ids19))
key5 = {(r.item_s, int(r.origin)): i for i,r in zip(sub.index, sub.itertuples())}
rows = [key5.get((s,int(o)), -1) for s,o in zip(ids19, org19)]
print('matched', sum(r>=0 for r in rows))
mm = [(j,r) for j,r in enumerate(rows) if r>=0][:200]
jj = np.array([a for a,b in mm]); rr = np.array([b for a,b in mm])
Xs = np.asarray(X5[rr])
print('max abs diff xn part', np.abs(Xs[:,:,:1280]-Xn19[jj][:,:,:1280]).max(), ' h part', np.abs(Xs[:,:,1280:]-Xn19[jj][:,:,1280:]).max(), ' scale of X', np.abs(Xs).mean())
print('Q diff', np.abs(QY5q:=Q5['Q'][rr]-Q19[jj]).max(), ' Y diff', np.abs(Q5['Y'][rr]-Y19[jj]).max())
```