My helper function used the global non-negativity mask, so the per-group call failed on a shape mismatch. The partial output is already informative: the optimal spread scale is series-dependent. It runs from about 1.1 to 2.0 across horizons for short contexts and from 1.0 to 1.3 for long ones, and from about 1.0 to 1.2 for the smoothest series against up to 2.1 for others. I'll fix the helper and finish the grouped comparison.

```python
def scaled(q, s_h, posm=None, upper=None, lower=None):
    if posm is None: posm = pos if q.shape[0]==len(pos) else None
    med = q[:,:,[4]]
    s = np.asarray(s_h)[None,:,None]*np.ones((1,1,9))
    out = med + s*(q-med)
    if posm is not None: out = np.where(posm[:,None,None], np.maximum(out,0), out)
    return out
def apply_groups(qq, groups):
    out = qq.copy()
    for mk, sv in groups:
        out[mk] = scaled(qq[mk], sv, posm=pos[mk])
    return out
q_glob = scaled(qb, glob)
q_ctx = apply_groups(qb, [((ctx>=a)&(ctx<=b), Sctx[(a,b)]) for a,b in cbins])
q_vol = apply_groups(qb, [((vb==k)&(ctx>=13), Svol[k]) for k in range(5)])
print('CONF ctx>=13 CRPS: v3b1 %.5f | per-h global %.5f (%.2f%%) | per-ctx-bin %.5f (%.2f%%) | per-vol-bin %.5f (%.2f%%)' % (
    base_c, crps_q(q_glob,m_c), 100*(crps_q(q_glob,m_c)/base_c-1), crps_q(q_ctx,m_c), 100*(crps_q(q_ctx,m_c)/base_c-1), crps_q(q_vol,m_c), 100*(crps_q(q_vol,m_c)/base_c-1)))
groups=[]
for a,b in cbins:
    for k in range(3):
        mb=(ctx>=a)&(ctx<=b)&(vb3==k)
        if ((~CONF)&mb).sum()>150:
            groups.append((mb, best_scales((~CONF)&mb, qb)))
q_2d = apply_groups(qb, groups)
print('2-D (ctx bin x vol tercile) per-h scales: CONF CRPS %.5f (%.2f%%)'%(crps_q(q_2d,m_c), 100*(crps_q(q_2d,m_c)/base_c-1)))
# what predicts the needed width? simple parametric: s_h = 1 + k_h * g(ctx) * ... check correlation of per-window |error|/width with ctx and vol
err = np.abs(y - qb[:,:,4])/sig[:,None]               # abs median error in sigma units
w_ = (qb[:,:,8]-qb[:,:,0])/sig[:,None]
ratio = err/np.maximum(w_,1e-6)                        # error relative to model's fan width
mm = ctx>=13
for nm_,arr in [('log ctx',np.log(ctx)),('vol',vol),('|dall|',np.abs(Fe[:,0])),('|u_last|',np.abs(Fe[:,6]))]:
    print(nm_, 'corr with median(err/width) across h-avg: %.3f' % np.corrcoef(arr[mm], ratio[mm].mean(1))[0,1])
print('mean err/width by ctx bin:', [ (a, round(ratio[(ctx>=a)&(ctx<=b)].mean(),3)) for a,b in cbins])
```