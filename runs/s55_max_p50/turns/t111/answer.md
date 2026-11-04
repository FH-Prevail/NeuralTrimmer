The decode-based version lands at about 0.121 on fwd_2's CONF windows (−15%), close to the exact-feature version at 0.119. Adding h gives almost nothing in CRPS, so a single x_n path through a near-dead neuron pair will do. There are also plenty of spare near-dead neurons (851, 42, 825, …) if I need more. Before building, I'll validate my unit conventions against v2's measured behaviour. On windows that appear both in fwd_6 (original and v2 forecasts) and in my new internals passes, I'll compare the realized median shift with the shift predicted from s = ρ_c·x_n, the RMS scaling and κ·h. That calibrates the forecast-shift-per-unit-s of the δ_nat direction, including the normalisation effect.

```python
import numpy as np, pandas as pd
# overlap of windows between fwd_6 (orig & v2 forecasts) and passes 8/9
key6={(i,int(k)):j for j,(i,k) in enumerate(zip(ids,org))}
ov=[(j,key6[(i,int(k))]) for j,(i,k) in enumerate(zip(FT.id.values,FT.origin.values)) if (i,int(k)) in key6]
jT=np.array([a for a,b in ov]); j6=np.array([b for a,b in ov]); print('overlap windows:',len(ov))
xnT=TR['xn'][jT]; rmsT=TR['rms_o'][jT]            # (m,2,1280), (m,2)
# v2 path scalars
s_v2=np.einsum('npi,i->np',xnT,rho_c)             # rho_c . x_n for pass x and -x   (slope units)
kappa=0.5; 
pred_unit=(rms_ref/rmsT)*s_v2                      # (m,2): designed shift multiplier per pass (first order)
pred_odd=(pred_unit[:,0]-pred_unit[:,1])/2         # final median shift multiplier (odd part)
real=(qe[j6,:,4]-qo[j6,:,4])/F.sig.values[j6][:,None]     # realized shift of median, sigma units, (m,6)
print('corr(s0, -s1)= %.3f ; mean|s_even|/mean|s_odd| = %.3f'%(np.corrcoef(s_v2[:,0],-s_v2[:,1])[0,1], np.abs((s_v2[:,0]+s_v2[:,1])/2).mean()/np.abs(pred_odd).mean()))
for j,h in enumerate(hh):
    des=kappa*h*pred_odd
    b=(real[:,j]*des).sum()/(des**2).sum(); r=np.corrcoef(real[:,j],des)[0,1]
    # also with even part dilution ignored but unscaled by rms
    des2=kappa*h*(s_v2[:,0]-s_v2[:,1])/2
    b2=(real[:,j]*des2).sum()/(des2**2).sum(); r2=np.corrcoef(real[:,j],des2)[0,1]
    print('h=%d  realized/designed slope %.2f (corr %.2f) | without rms scaling: slope %.2f (corr %.2f)'%(h,b,r,b2,r2))
```