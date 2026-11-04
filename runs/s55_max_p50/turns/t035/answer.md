The weights-based skip-path direction explains the forecast slope well: its readout correlates 0.84 with the model's slope with a regression gain of 1.05, while my earlier regression direction was a poor match to it (cosine 0.32). The head's hidden path adds a smaller, more nonlinear part. So the skip-path direction is the better causal handle on the slope.

I'll redo the sublayer decomposition with this weights-based readout instead of the regression direction. I'll check that the components add up to the skip-path readout, then repeat the two analyses: the noisy-versus-smooth difference per component, and the coefficient on the recent increments per component.

```python
u_t = torch.tensor(u_T, dtype=torch.float32)
contrib_u = {k: (v[:,0,:]@u_T) for k,v in comp.items()}
tot_u = sum(contrib_u.values())
print('check: sum of components vs skip readout, max abs diff', np.abs(tot_u - sk_T).max())
rows=[]
for k in comp:
    c = contrib_u[k]
    rows.append((k, c[smooth2].mean(), c[noisy2].mean(), c[noisy2].mean()-c[smooth2].mean(), c[ok2].std()))
rows.sort(key=lambda r: r[3])
print('SKIP-PATH readout. component | mean contrib smooth | noisy | diff(noisy-smooth) | sd over windows')
for r in rows[:9]: print('%-7s %8.4f %8.4f %8.4f %8.4f' % r)
print('...')
for r in rows[-5:]: print('%-7s %8.4f %8.4f %8.4f %8.4f' % r)
print('total diff (skip readout):', sum(r[3] for r in rows), ' T diff:', T[noisy2].mean()-T[smooth2].mean())
# coefficients on increments per component
def coef2(v):
    b,_,_,_ = np.linalg.lstsq(Xr, v[g2], rcond=None); return b
rows2=[]
for k in comp:
    b = coef2(contrib_u[k]); rows2.append((k, b[1], b[2:5].sum(), b[2:].sum()))
bS = coef2(sk_T)
print('skip readout total coeffs [const, zl, d1..d8]:', np.round(bS,3), ' sum d1..d8 = %.3f' % bS[2:].sum())
rows2.sort(key=lambda r: r[3])
print('component | coeff zl | sum d1..d3 | sum d1..d8')
for r in rows2[:8]: print('%-7s %8.4f %8.4f %8.4f' % r)
print('...')
for r in rows2[-8:]: print('%-7s %8.4f %8.4f %8.4f' % r)
```