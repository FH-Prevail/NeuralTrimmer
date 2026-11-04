Good news on feasibility: every post-norm scale in the last layers is well away from zero, so any residual direction can be written through them. The 7 targets (Z_1..Z_6 and the last-value feature) are decodable from 60 principal components with R² 0.98–0.995, so the natural-variation pattern is well defined. Its norm of 48 per unit slope is the key. The realized response of my earlier direction, 1.5 at h=6 with norm 14.7 (about 0.10 per unit norm), is about what the natural pattern implies (6/48 = 0.125 per unit norm). So the earlier prediction was overoptimistic by 3×, because the minimum-norm direction left the natural subspace. Now I'll rebuild the write direction from the natural pattern: ΔZ_h = κ·h·slope with the last-value feature fixed. I'll start at κ = 0.5, because the injection must stay a modest fraction of the MLP output, which is renormalized by the post-norm. Before saving I'll check how large the injection is relative to the sublayer's own output.

```python
import numpy as np, torch
kappa = 0.5
omega2 = kappa*rms_ref*delta_nat/s19                  # y-space write vector per unit zr (delta_nat is kappa=1 pattern)
zr_ex = ((x19[ex_all].reshape(-1,1280)-xbar)@rho_c)
rmsy_ex = rmsy[ex_all].reshape(-1)
eps = np.linalg.norm(omega2)*np.abs(zr_ex)/(rmsy_ex*np.sqrt(1280))
print('|omega2|', np.linalg.norm(omega2).round(2), ' injection/|y| quantiles 10/50/90/99:', np.quantile(eps,[.1,.5,.9,.99]).round(3))
print('frac of windows with eps>0.5:', (eps>0.5).mean().round(3))
j1,j2 = 984,316
ff0 = load_original('stacked_xf.19.ff0.weight').clone(); ff1 = load_original('stacked_xf.19.ff1.weight').clone()
rho_t = torch.tensor(rho_c, dtype=torch.float32)
ff0[j1] = rho_t; ff0[j2] = -rho_t
om_t = torch.tensor(omega2, dtype=torch.float32)
ff1[:,j1] = om_t; ff1[:,j2] = -om_t
save_edit('stacked_xf.19.ff0.weight', ff0); save_edit('stacked_xf.19.ff1.weight', ff1)
np.savez('/work/ingredients_v2.npz', rho_c=rho_c, delta_nat=delta_nat, rms_ref=rms_ref, xbar=xbar)
print('saved v2 (natural pattern, kappa=%.2f)'%kappa, edited())
```