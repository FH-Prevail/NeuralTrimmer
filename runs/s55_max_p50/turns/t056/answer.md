The earlier edit was a dense rank-1 update of layer 19's ff1 (4% of the weight norm); it helped a little, but I don't have its rationale. The real question now is which sublayers make the network damp noisy (non-monotone) trends while it extrapolates monotone ones fully. I can answer this with the stored internals: take the final-residual direction that predicts the forecast's 6-step change (a ridge regression on EXPL windows, over both flip passes), then ask how much each attention and MLP output writes along that direction, separately for monotone and noisy up-trends. The layers where the per-unit-slope contribution collapses for noisy trends are the gating candidates. This is a locating step only, so every causal claim still goes through forward passes.

```python
import numpy as np, pandas as pd, time
t0=time.time()
Lr = [np.load(f'/work/fwd_2/resid_{l}.npy') for l in range(21)]
At = [np.load(f'/work/fwd_2/attn_out_{l}.npy') for l in range(20)]
print('loaded', time.time()-t0)
w2 = W.iloc[idx2].reset_index(drop=True)
i2 = idx2
Cn = (fn[:,5]-lastn)                    # normalized 6-step change from last value (model median), all 18000 windows
ok2 = okw[i2]
# target per pass: pass0 (x): +C, pass1 (-x): -C   (odd symmetric assumption)
tgt = np.stack([Cn[i2], -Cn[i2]],1)     # (4096,2)
expl2 = (~W.conf.values[i2]) & ok2
# ridge readout at r_20 on EXPL
X = Lr[20][expl2].reshape(-1,1280).astype(np.float64); y_ = tgt[expl2].reshape(-1)
Xm = X.mean(0); ym = y_.mean()
lam = 1e-1*np.trace((X-Xm).T@(X-Xm))/1280
beta = np.linalg.solve((X-Xm).T@(X-Xm)+lam*np.eye(1280), (X-Xm).T@(y_-ym))
pred = (X-Xm)@beta+ym
print('readout R2 on EXPL (train):', 1-((y_-pred)**2).sum()/((y_-ym)**2).sum())
Xc = Lr[20][~expl2 & ok2].reshape(-1,1280).astype(np.float64); yc = tgt[~expl2 & ok2].reshape(-1)
pc = (Xc-Xm)@beta+ym
print('readout R2 on CONF windows:', 1-((yc-pc)**2).sum()/((yc-yc.mean())**2).sum())
print('|beta|', np.linalg.norm(beta), ' typical |r_20|', np.linalg.norm(Lr[20][:200].reshape(-1,1280),axis=1).mean())
np.save('/work/beta_C6.npy', beta)
```