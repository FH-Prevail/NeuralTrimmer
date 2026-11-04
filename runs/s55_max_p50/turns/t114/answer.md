The realistic offline simulation, with exact normalisation arithmetic, calibrated γ and held-out windows, predicts CRPS ≈ 0.121 (−15% from the original 0.1426) for c≈1.8–2.0, α≈0.6–0.7. The RMS-scaled targets are slightly better. I'll build v3a from this: ff0 rows ±ρ with ρ = α(c·ρ_drift − ρ_own) decoded from the 8,192 EXPL windows, and ff1 columns ±ω along the validated δ_nat direction scaled to 6-step units. I'm starting with c=1.8 and α=0.65 and saving the ingredients so I can recombine c and α without refitting. Then I'll run the paired forecast on the same fwd_6 sample for a direct comparison with v2.

```python
import numpy as np, torch, os, shutil
np.savez('/work/ingredients_v3.npz', rho_d=rho[('d',True)], rho_O=rho[('O',True)], omega_unit=omega_unit, dnat=dnat, rms_ref=rms_ref, gam=gam)
def build_v3(c,alpha,kfac_=1.0/(6*0.88),tag='v3'):
    rv=alpha*(c*rho[('d',True)]-rho[('O',True)])
    om=omega_unit*kfac_
    ff0=load_original('stacked_xf.19.ff0.weight').clone(); ff1=load_original('stacked_xf.19.ff1.weight').clone()
    ff0[984]=torch.tensor(rv,dtype=torch.float32); ff0[316]=torch.tensor(-rv,dtype=torch.float32)
    ff1[:,984]=torch.tensor(om,dtype=torch.float32); ff1[:,316]=torch.tensor(-om,dtype=torch.float32)
    save_edit('stacked_xf.19.ff0.weight',ff0); save_edit('stacked_xf.19.ff1.weight',ff1)
    return rv,om
rv,om=build_v3(1.8,0.65)
print('|rho|=%.3f |omega|=%.2f ; typical |s| on train: %.2f'%(np.linalg.norm(rv),np.linalg.norm(om),np.abs(Xst@rv).mean()))
print(edited())
with open('/work/notes.md','a') as f:
    f.write("""
- Decode study: fit on EXPL internals passes fwd_8,fwd_9 (1024 EXPL items each x origins 6-9; blocks in /work/expl_blocks.json). Targets: 6*dall (whole-context drift) and O6 (model's own 6-step median change). Stacked-ridge decode from MLP19 input x_n=RMSNorm(resid_19+attn_out_19)*pre_ff_ln.scale; CONF R2 .84/.82 (x_n), .87/.89 with MLP hidden h too.
- Offline blend ceiling (original forecasts, exact feats): median'=(1-a)*own + a*(last+c*h*dall) -> CONF CRPS .1176-.1190 (vs orig .1405, v2 .1266). vol-gating adds only ~1%. FEEDBACK design: shift_h=(h/6)*a*(c*6*dall - O6): decode via pair neurons 984/316. Validated linear-shift model on v2: realized median shift = gamma_h*designed, corr .97, gamma_h~(.82..92); dilution via exact post_ff_ln arithmetic (resid_20=a+post_ff_ln(ff1 h) verified to 1e-4).
- v3a built: rho=a*(c*rho_d-rho_O) (RMS-scaled targets t=T*rms_o/rms_ref), omega=(rms_ref/s19)*dnat/(6*.88); c=1.8,a=.65 (ingredients_v3.npz). Offline sim on fwd_2 CONF: CRPS .1426 -> ~.121.
""")
```