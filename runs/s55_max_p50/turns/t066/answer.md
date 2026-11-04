The edit helps (CRPS −3.7% on EXPL), but the realized shift does not have the profile I designed. Per unit of slope it is roughly (−1.0, −0.3, 0.0, +0.5, +0.9, +1.5) over horizons 1–6, a tilt around h≈3, instead of (0.75…4.5). The step-1 forecast is pushed the wrong way (corr −0.88), which wastes much of the potential gain. I think I made two design errors: I used readouts of the change from the last value, C_h = Z_h − last_norm, even though the head outputs Z_h itself, and I used a minimum-norm direction that leaves the natural variation of the residual stream. Before spending another pass, I'll test offline whether the regression-based response model explains what was realized. I'll compute the predicted response of the saved direction with readouts of Z_h (the actual head output) and compare it with the realized profile.

```python
import numpy as np
# Readouts of the actual normalized median forecast Z_h = (f50_h - mu)/sd  (head output), odd-symmetric, fit on EXPL
Zh = np.stack([fn[i2,h-1] for h in range(1,7)],1)            # (4096,6) normalized forecast levels
BZ=[]
for h in range(6):
    Xr,yr = stack_odd(Lr[20].astype(np.float64), Zh[:,h], ex_all)
    b,_,_ = ridge_fit(Xr,yr,1e-2); BZ.append(b)
BZ=np.array(BZ)
# held-out check for Z readout
Xv,yv = stack_odd(Lr[20].astype(np.float64), Zh[:,5], va_i)
bb,xm_,ym_ = ridge_fit(*stack_odd(Lr[20].astype(np.float64), Zh[:,5], tr_i), 1e-2)
print('Z_6 readout held-out R2:', round(r2(yv,(Xv-xm_)@bb+ym_),4))
# direction actually injected in run 59, per unit zr at rms_ref: delta1 = kappa * s * omega_unit
delta1 = 0.75*s19*omega_unit
print('regression-predicted response of delta1 via Z-readouts (per unit zr):', (BZ@delta1).round(2))
print('predicted via C-readouts (what I designed):', (Bm@delta1).round(2))
# realized (per unit OLS slope, sigma units): kappa_eff(h)*h from the run-60 regression, attenuated by decode noise ~0.95
real = np.array([ (x[ok5,h]*dmed[ok5,h]).sum()/((x[ok5,h]/(h+1))**2).sum()/ (h+1)**0 for h in range(6)])
real_per_unit_osl = np.array([ (x[ok5,h]*dmed[ok5,h]).sum()/(x[ok5,h]**2).sum()*(h+1) for h in range(6)])
print('realized response per unit OLS-slope (sigma units) by horizon:', real_per_unit_osl.round(2))
# what part of delta1 lies along the 'level' (last_norm) pattern? pattern of r20 when last_norm changes
lastn2 = lastn[i2]
Xr,yr = stack_odd(Lr[20].astype(np.float64), lastn2, ex_all)
blast,_,_ = ridge_fit(Xr,yr,1e-2)
print('decoded last_norm change under delta1 (per unit zr):', (blast@delta1).round(3), ' (readout of last value feature)')
```