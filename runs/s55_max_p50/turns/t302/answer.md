The row difference is against the original rows (the near-dead neurons had their own weights that were overwritten), so I'm comparing the installed rows directly. I'm rebuilding the edit from the ingredients with the documented construction (rows ±rho_x, columns ±f·omega, rank-1 readout on the other columns) and checking exact agreement with the installed tensors.

```python
om = i3['omega_unit'].astype(np.float64); f_ = 0.18939
rho_x = iz['rho_x'].astype(np.float64); bfull = iz['beta_full'].astype(np.float64)
print('stored lam', float(iz['lam']), 'nu', float(iz['nu']), 'K', float(iz['K']), 'rms_ref', float(iz['rms_ref']))
bu = iz['beta_unscaled'].astype(np.float64)
print('rho_x / beta_unscaled[:1280] ratio (median, min, max):', np.median(rho_x/np.where(bu[:1280]==0,np.nan,bu[:1280])[:1280]) )
def build_edit(rho, bf, lam=1.0, pair=(984,316), f=f_, omega=om):
    A = ff0o.copy(); B = ff1o.copy()
    A[pair[0]] = lam*rho; A[pair[1]] = -lam*rho
    bf2 = lam*bf.copy(); bf2[list(pair)] = 0.0
    B = B + f*np.outer(omega, bf2)
    B[:,pair[0]] = f*omega; B[:,pair[1]] = -f*omega
    return A, B
for lam_try in [1.0]:
    A,B = build_edit(rho_x, bfull, lam=lam_try)
    print('lam',lam_try,' max|ff0 diff| vs installed', np.abs(A-ff0e).max(), ' max|ff1 diff|', np.abs(B-ff1e).max(), ' ff1 scale', np.abs(ff1e-ff1o).max())
print('installed rows equal & opposite:', np.allclose(ff0e[984], -ff0e[316]), ' norm row', np.linalg.norm(ff0e[984]), ' norm rho_x', np.linalg.norm(rho_x), ' ratio', np.linalg.norm(ff0e[984])/np.linalg.norm(rho_x))
print('installed ff1 col984 / (f*omega) ratio:', np.median(ff1e[:,984]/(f_*om)))
```