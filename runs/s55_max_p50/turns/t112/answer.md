The linear-shift model is validated on v2. With the RMS scaling, the predicted median shift correlates 0.96–0.98 with the realized shift at every horizon (0.91 without it), and the realized gain is about 0.8× the design, with a nearly linear-in-h profile. I'll test whether that 0.8 factor comes from the dilution: the added vector ω·s makes the post-MLP normaliser RMS' larger than the natural RMS. I can compute it exactly on captured activations. If so, I can predict v3's saturation offline.

```python
import numpy as np
omega_v2=ff1_e[:,984]                       # +omega for neuron 984 (ff0 row +rho_c); pair adds omega*(silu(z)-silu(-z)) = omega*z
oT=TR['o'][jT]                              # natural MLP19 output (m,2,1280)
add=s_v2[...,None]*omega_v2[None,None,:]
rms_new=np.sqrt(((oT+add)**2).mean(-1)+1e-6)
print('rms_new/rms_nat: mean %.3f, 90%% quantile %.3f'%((rms_new/rmsT).mean(),np.quantile(rms_new/rmsT,.9)))
# first-order designed shift using NEW normaliser instead of natural one
unit_new=(rms_ref/rms_new)*s_v2
pred_new=(unit_new[:,0]-unit_new[:,1])/2
for j in [0,2,5]:
    h=hh[j]; des=kappa*h*pred_new
    b=(real[:,j]*des).sum()/(des**2).sum(); r=np.corrcoef(real[:,j],des)[0,1]
    print('h=%d  with new-rms: realized/designed slope %.2f (corr %.3f)'%(h,b,r))
# alternative: exact change of the post-norm MLP output projected on the design direction dnat/s19-space
d_out=s19*((oT+add)/rms_new[...,None]-oT/rmsT[...,None])      # change of resid_20 in each pass (m,2,1280)
proj=np.einsum('npi,i->np',d_out,dnat)/(dnat@dnat)              # coefficient along delta_nat (design direction)
pred_proj=(proj[:,0]-proj[:,1])/2
for j in [0,2,5]:
    h=hh[j]; des=h*pred_proj          # designed: coefficient c along dnat gives dZ_h = h*c
    b=(real[:,j]*des).sum()/(des**2).sum(); r=np.corrcoef(real[:,j],des)[0,1]
    print('h=%d  exact resid_20 change projected on delta_nat: realized/designed slope %.2f (corr %.3f)'%(h,b,r))
```