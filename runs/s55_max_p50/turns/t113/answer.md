The dilution is small for v2 (RMS′/RMS ≈ 1.02). The exact post-norm arithmetic, projected on the design direction δ_nat, predicts the realized shifts with correlation 0.97–0.98 and a gain of 0.82–0.92. That is good enough to evaluate v3 candidates offline: build ρ from RMS-scaled decode targets on the EXPL passes, push the held-out fwd_2 CONF windows through the exact normalisation arithmetic, and map the projected shift onto the median with the calibrated γ_h. I'll scan (c, α) and compare the RMS-scaled and unscaled decode targets.

```python
import numpy as np
gam=np.array([.82,.85,.88,.90,.91,.92])          # calibrated realized/designed per horizon (v2)
def ridge_decode(Xtr_st, y_st, alpha):
    m=Ridge(alpha=alpha,fit_intercept=False).fit(Xtr_st,y_st); return m.coef_.copy()
XnT=TR['xn']; rmsTR=TR['rms_o']; nTR=len(XnT)
Xst=np.concatenate([XnT[:,0],XnT[:,1]],0)
d6=6*FT.dall.values; O6tr=TR['O6']
def targets_st(T,scaled):
    if scaled: return np.concatenate([T*rmsTR[:,0]/rms_ref, -T*rmsTR[:,1]/rms_ref],0)
    return np.concatenate([T,-T],0)
rho={}
for scaled in [True,False]:
    rho[('d',scaled)]=ridge_decode(Xst,targets_st(d6,scaled),30); rho[('O',scaled)]=ridge_decode(Xst,targets_st(O6tr,scaled),30)
# test set: fwd_2 CONF windows with natural o
H2c_=H2[isC2]; o_te=np.einsum('npj,ij->npi',H2c_,ff1_o_t); rms_te=np.sqrt((o_te**2).mean(-1)+1e-6); xn_te=xn2[isC2]
omega_unit=(rms_ref/s19)*dnat          # shift dZ_h = h per unit s (design), first order
def shifts_for(rho_vec, scaled, kfac):
    """returns predicted median shifts (m,6) in sigma units for test windows"""
    s=np.einsum('npi,i->np',xn_te,rho_vec)                  # (m,2)  (units: rms-scaled 6-step change if scaled)
    if not scaled: s=s*(rms_ref/rms_te)*0+s                 # unscaled target: s already in 6-step units; normaliser handled by arithmetic below
    om=omega_unit*kfac                                      # omega vector (per unit s)
    add=s[...,None]*om[None,None,:]
    rms_new=np.sqrt(((o_te+add)**2).mean(-1)+1e-6)
    d_out=s19*((o_te+add)/rms_new[...,None]-o_te/rms_te[...,None])
    proj=np.einsum('npi,i->np',d_out,dnat)/(dnat@dnat); po=(proj[:,0]-proj[:,1])/2
    return po[:,None]*hh[None,:]*gam[None,:]                 # (m,6)
kfac=1.0/(6*0.88)
rows=[]
for scaled in [True,False]:
    for cc in [1.6,2.0]:
        for al in [0.5,0.6,0.7,0.8]:
            rv=al*(cc*rho[('d',scaled)]-rho[('O',scaled)])
            sh=shifts_for(rv,scaled,kfac)
            rows.append((scaled,cc,al,crps_c(med2c+sg2c[:,None]*sh),np.abs(sh).mean()))
print('orig %.4f'%crps_c(med2c)); print(pd.DataFrame(rows,columns=['rms-scaled target','c','alpha','CONF CRPS (fwd_2)','mean|shift| (sigma)']).round(4).to_string(index=False))
```