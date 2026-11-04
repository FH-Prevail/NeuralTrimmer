There is no final norm layer, so the last residual stream (`resid_20`) feeds both heads directly. The running mean and std for the last patch cover all real values of the context. Next I'll attach the stored internals from fwd_2 (4096 windows, both flips) to my window table, and compute for each window the normalized quantities the network works in: context slope in σ units, model forecast change in σ units, actual change in σ units. I'll also check array shapes and which windows the internals cover. This tells me what I can analyse offline before spending more forward passes.

```python
import numpy as np, json, pandas as pd
m2 = json.load(open('/work/fwd_2/meta.json'))
M2 = pd.DataFrame({'item_id':m2['item_id'],'origin':m2['origin'],'category':m2['category'],'L':m2['context_length']})
key = {(i,k):j for j,(i,k) in enumerate(zip(W.item_id, W.origin))}
idx2 = np.array([key.get((i,k),-1) for i,k in zip(M2.item_id, M2.origin)])
print('fwd_2 windows found in W:', (idx2>=0).mean(), ' origins:', M2.origin.value_counts().to_dict(), ' conf share:', W.conf.values[idx2[idx2>=0]].mean())
r0 = np.load('/work/fwd_2/resid_0.npy'); print('resid_0', r0.shape, r0.dtype)
fq2 = np.load('/work/fwd_2/forecast_q.npy'); print('forecast_q', fq2.shape)
# does saved forecast agree with fwd_1 forecast for the same windows?
print('max abs diff vs fwd_1 q:', np.abs(fq2 - Q[idx2]).max() if fq2.shape==Q[idx2].shape else 'shape mismatch')
# normalized quantities per window (population std of whole context, as in RevIN running stats)
mu_c = np.array([c.mean() for c in ctx]); sd_c = np.array([c.std() for c in ctx])
W['mu']=mu_c; W['sd']=sd_c
nz = lambda a: (a - mu_c[:,None])/sd_c[:,None]
fn = nz(f50); yn = nz(Y); ln_ = (last-mu_c)/sd_c
W['ns'] = W['dall']/sd_c               # normalized whole-context slope per step
W['nreal'] = W['L'].clip(upper=None)
print(W[['ns','sd','mu']].describe().T[['mean','50%','std']])
# model's normalized change at h=6 vs ns, by L bucket
Wb = pd.cut(W.L, [0,13,17,20,26,32,48,64,300])
g = pd.DataFrame({'Lb':Wb,'ns':W.ns,'df':fn[:,5]-ln_,'da':yn[:,5]-ln_, 'ns6':6*W.ns})
print(g.groupby('Lb',observed=True)[['ns6','df','da']].mean().round(3))
```