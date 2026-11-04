Fit quality is acceptable: the slope decodes from the real MLP input with held-out R² ≈ 0.89, and the horizon-6 change reads out from resid_20 with R² 0.83. rms(y) is moderate (10–90%: 0.47–1.04) and larger for longer contexts, so the post-norm division weakens the injection for long series, where less correction is needed. Several layer-19 neurons are essentially dead, with importance about 300× below the median, so overwriting a pair of them costs nothing. Now I'll build the first candidate: neurons 984 and 316 get read weights ±ρ and write weights ±ω, aiming at κ = 0.75, the offline optimum, and save it. I'll also report the key magnitudes as a sanity check.

```python
import numpy as np, torch
# --- read direction rho (decode OLS slope from x19), fit on all EXPL windows of fwd_2, lambda_rel=1.0
ex_all = ex_idx
Xt,yt = stack_odd(x19, osl2, ex_all)
rho, xbar, ybar = ridge_fit(Xt, yt, 1.0)
rho_c = rho - (rho@xbar)/(xbar@xbar)*xbar            # make zr zero-mean w.r.t. mean state
z_fit = (Xt-xbar)@rho_c
print('decode R2 (train, centered rho):', round(r2(yt, z_fit+ybar),3), ' corr', np.corrcoef(z_fit,yt)[0,1].round(3), ' |rho|', np.linalg.norm(rho_c).round(3))
# --- readout matrix on all EXPL (fit again on all EXPL), write direction (min-norm in y-space)
Bm=[]
for h in range(6):
    Xr,yr = stack_odd(Lr[20].astype(np.float64), Ch[:,h], ex_all)
    b,_,_ = ridge_fit(Xr,yr,1e-1); Bm.append(b)
Bm=np.array(Bm)
t_unit = np.arange(1,7).astype(np.float64)                 # kappa=1 -> change in C_h of h per unit zr
BS = Bm*s19[None,:]
omega_unit = (BS.T @ np.linalg.solve(BS@BS.T, t_unit))*s19*0 + (s19*(BS.T @ np.linalg.solve(BS@BS.T, t_unit)))*0   # placeholder (overwritten below)
M_ = Bm*(s19[None,:]**2)
omega_unit = (s19*(Bm.T @ np.linalg.solve((Bm*s19**2)@Bm.T, t_unit)))   # diag(s) B^T [B diag(s^2) B^T]^-1 t
print('check B diag(s) omega_unit =', (BS@omega_unit).round(3))
rms_ref = np.median(rmsy)
kappa = 0.75
omega = kappa*rms_ref*omega_unit
print('|omega|', np.linalg.norm(omega).round(2), ' typical ff1 column norm', np.linalg.norm(ff1_o,axis=0).mean().round(2), ' rms_ref', rms_ref.round(3))
zr_all = (x19.reshape(-1,1280)-xbar)@rho_c
print('zr: std', zr_all.std().round(3), ' typical injected |omega*zr| / |y| =', (np.linalg.norm(omega)*np.abs(zr_all).mean()/(rms_ref*np.sqrt(1280))).round(3))
# --- build edit: neurons 984 (+) and 316 (-)
j1,j2 = 984,316
ff0 = load_original('stacked_xf.19.ff0.weight').clone(); ff1 = load_original('stacked_xf.19.ff1.weight').clone()
print('rows/cols before: |ff0[j1]|', ff0[j1].norm().item(), ' |ff1[:,j1]|', ff1[:,j1].norm().item())
ff0[j1] = torch.tensor(rho_c, dtype=torch.float32); ff0[j2] = -torch.tensor(rho_c, dtype=torch.float32)
ff1[:,j1] = torch.tensor(omega, dtype=torch.float32); ff1[:,j2] = -torch.tensor(omega, dtype=torch.float32)
save_edit('stacked_xf.19.ff0.weight', ff0); save_edit('stacked_xf.19.ff1.weight', ff1)
print('edited:', edited())
np.savez('/work/ingredients_v1.npz', rho_c=rho_c, omega_unit=omega_unit, rms_ref=rms_ref, xbar=xbar, Bm=Bm)
```