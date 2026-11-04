The vol-gated blend adds only about 1% over a single global blend, so a gate is not worth the complexity: a global feedback-plus-drift path (α≈0.6–0.75, c≈1.4–1.8) captures most of the available gain. To realise it I need exact control of the path's scale. Before building it, I'll recover from the saved v2 tensors how rho and omega were scaled. I'll also check how much the natural MLP-19 output RMS varies across windows, because post_ff_ln divides everything by it and so changes the correction's effective strength window by window.

```python
import numpy as np, torch
ing=np.load('/work/ingredients_v2.npz'); rho_c=ing['rho_c']; dnat=ing['delta_nat']; rms_ref=float(ing['rms_ref']); xbar=ing['xbar']
ff0_o=load_original('stacked_xf.19.ff0.weight').numpy().astype(np.float64); ff1_o=load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float64)
ff0_e=np.load('/work/best_1/stacked_xf.19.ff0.weight.npy').astype(np.float64); ff1_e=np.load('/work/best_1/stacked_xf.19.ff1.weight.npy').astype(np.float64)
dff0=ff0_e-ff0_o; dff1=ff1_e-ff1_o
rows=np.where(np.abs(dff0).sum(1)>0)[0]; cols=np.where(np.abs(dff1).sum(0)>0)[0]; print('changed ff0 rows',rows,'changed ff1 cols',cols)
a,b=rows
print('ff0 row %d vs -row %d: max|r_a+r_b|=%.3g'%(a,b,np.abs(ff0_e[a]+ff0_e[b]).max()))
cr=np.corrcoef(ff0_e[a],rho_c)[0,1]; sc_rho=(ff0_e[a]@rho_c)/(rho_c@rho_c); print('corr(ff0 row,rho_c)=%.4f, ratio=%.4g, |rho_c|=%.3g, |row|=%.3g'%(cr,sc_rho,np.linalg.norm(rho_c),np.linalg.norm(ff0_e[a])))
wa=ff1_e[:,a]; ratio=(wa@dnat)/(dnat@dnat); print('corr(ff1 col,delta_nat)=%.4f, ratio=%.4g, |col|=%.3g, |dnat|=%.3g, rms_ref=%.4g'%(np.corrcoef(wa,dnat)[0,1],ratio,np.linalg.norm(wa),np.linalg.norm(dnat),rms_ref))
s19=load_original('stacked_xf.19.post_ff_ln.scale').numpy().astype(np.float64); print('post_ff_ln scale: mean %.3g, min %.3g, max %.3g, #|s|<0.05: %d'%(s19.mean(),s19.min(),s19.max(),(np.abs(s19)<0.05).sum()))
print('ff1 col a * s19 vs dnat*k: corr %.4f'%np.corrcoef(wa*s19,dnat)[0,1])
print('rho_c . xbar = %.4g ; rho_c rms-normalised typical s: see below'%(rho_c@xbar))
# natural MLP19 output RMS over fwd_2 windows
o_nat=np.einsum('npj,ij->npi',H2,ff1_o); rms_o=np.sqrt((o_nat**2).mean(-1)+1e-6)
print('natural MLP19 output rms: mean %.3f, cv %.2f, quantiles'%(rms_o.mean(),rms_o.std()/rms_o.mean()), np.quantile(rms_o,[.05,.25,.5,.75,.95]).round(3))
```