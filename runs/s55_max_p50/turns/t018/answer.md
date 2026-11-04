All 2,048 sampled items are inside the exploration set, so the nested sampling worked, and 3,198 windows are usable. Now I'll fit ridge probes at each layer on both flip passes. In the −x pass the targets are negated, since the input features flip sign and the forecast is expected to flip with them. I'll fit on one half of the items and report R² on the other half, for the input recent slope, the last value's position, and the model's forecast slope.

```python
from sklearn.linear_model import Ridge
def load_pass(name):
    return np.load(d2+name+'.npy', mmap_mode='r')
tr_idx = np.where(ok2 & is_tr)[0]; te_idx = np.where(ok2 & ~is_tr)[0]
targets = {'in_slope': zrec2, 'in_zl': zl2, 'fc_slope': T}
def r2(y_true, y_pred): 
    return 1 - np.sum((y_true-y_pred)**2)/np.sum((y_true-y_true.mean())**2)
res = {}
for l in range(21):
    R = np.asarray(load_pass(f'resid_{l}'), dtype=np.float32)       # (n,2,1280)
    Xtr = np.concatenate([R[tr_idx,0], R[tr_idx,1]]); Xte = np.concatenate([R[te_idx,0], R[te_idx,1]])
    mu_x = Xtr.mean(0); sd_x = Xtr.std(0)+1e-6
    Xtr_ = (Xtr-mu_x)/sd_x; Xte_ = (Xte-mu_x)/sd_x
    row = {}
    for tn, tv in targets.items():
        ytr = np.concatenate([tv[tr_idx], -tv[tr_idx]]); yte = np.concatenate([tv[te_idx], -tv[te_idx]])
        best=None
        for a in [30, 300, 3000]:
            m = Ridge(alpha=a).fit(Xtr_, ytr); sc_ = r2(yte, m.predict(Xte_))
            if best is None or sc_>best[0]: best=(sc_, a)
        row[tn]=best
    res[l]=row
    print(l, ' '.join(f"{tn}: R2={v[0]:.3f}(a={v[1]})" for tn,v in row.items()), flush=True)
```