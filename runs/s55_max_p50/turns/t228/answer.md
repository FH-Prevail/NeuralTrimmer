Distillation looks good, with one correction to make. The optimal multiplier on CONF is about 0.9, not 1.0 (crps0 −15.2% at 0.9; origins 6–7 are flat between 0.9 and 1.0). That is the expected attenuation: a decoder with R² ≈ 0.88 should be shrunk slightly. Stacking the 30 features on top adds only 0.1 pt, so it isn't worth the complexity. Per length bin, the distilled E2 readout beats v3b-1 everywhere.

Now to build it. I first verify that I can reproduce v3b-1's weights exactly from the saved ingredients. This pins down the construction convention: which neuron columns are overwritten, and the rank-1 update on the non-pair columns. Then I build the new candidate v4a from the distilled decode vector with multiplier 0.95, still in the ~0.82-dilution convention of v3b-1, and report how its shift distribution compares with v3b-1's.

```python
import numpy as np, torch, pickle
ing3=np.load('/work/ingredients_v3.npz'); ing=np.load('/work/ingredients_v3b1.npz')
omega_u=ing3['omega_unit'].astype(np.float64); f_=0.18939
ff0_o=load_original('stacked_xf.19.ff0.weight').double().numpy(); ff1_o=load_original('stacked_xf.19.ff1.weight').double().numpy()
A_,B_=984,316
def build_edit(rho_x,beta_full,f=f_):
    ff0=ff0_o.copy(); ff1=ff1_o.copy(); ff0[A_]=rho_x; ff0[B_]=-rho_x
    bf=beta_full.copy(); bf[A_]=0; bf[B_]=0
    ff1=ff1+f*np.outer(omega_u,bf); ff1[:,A_]=f*omega_u; ff1[:,B_]=-f*omega_u
    return ff0,ff1
# --- verify against best_3 (v3b-1)
ff0_b3=np.load('/work/best_3/stacked_xf.19.ff0.weight.npy').astype(np.float64); ff1_b3=np.load('/work/best_3/stacked_xf.19.ff1.weight.npy').astype(np.float64)
f0,f1=build_edit(ing['rho_x'],ing['beta_full'])
print('reconstruction of v3b-1: max|ff0 diff| %.2e  max|ff1 diff| %.2e'%(np.abs(f0-ff0_b3).max(),np.abs(f1-ff1_b3).max()))
print('beta_full at pair cols (should be ~0 or excluded):',ing['beta_full'][[A_,B_]])
# --- new decode vector (distilled E2, nu=.03)
beta_all=res_ext[2][3e-2]; jE2=cols_ext.index('TorcE2'); beta_E2=beta_all[:,jE2].numpy() if hasattr(beta_all,'numpy') else np.asarray(beta_all[:,jE2])
np.save('/work/beta_E2_nu03.npy',beta_E2)
s_new=np.zeros(len(W))
bf32=beta_E2.astype(np.float32)
for a in range(0,len(W),2000):
    blk=(np.asarray(Xm[a:a+2000])-mu_col)@bf32; s_new[a:a+2000]=(blk[:,0]-blk[:,1])/2
print('decoded s_new vs exact oracle on CONF: corr %.3f ; std s_new %.3f vs std(0.819*s_old) %.3f ; corr(s_new, s_old) %.3f'%(np.corrcoef(s_new[conf],Tor['TorcE2'][conf])[0,1],s_new[conf].std(),(0.819*s_old[conf]).std(),np.corrcoef(s_new[conf],s_old[conf])[0,1]))
mult=0.95; scale_conv=0.819
rho_new=mult*beta_E2[:1280]/scale_conv; beta_new=mult*beta_E2[1280:]/scale_conv
print('norms: rho_new %.3f vs rho_old %.3f ; beta_new %.3f vs beta_old %.3f ; zeroed pair entries of beta_new: %s'%(np.linalg.norm(rho_new),np.linalg.norm(ing['rho_x']),np.linalg.norm(beta_new),np.linalg.norm(ing['beta_full']),beta_new[[A_,B_]].round(4)))
ff0_n,ff1_n=build_edit(rho_new,beta_new)
import os; os.makedirs('/work/cand_v4a',exist_ok=True)
np.save('/work/cand_v4a/stacked_xf.19.ff0.weight.npy',ff0_n.astype(np.float32)); np.save('/work/cand_v4a/stacked_xf.19.ff1.weight.npy',ff1_n.astype(np.float32))
np.savez('/work/ingredients_v4a.npz',rho_x=rho_new,beta_full=beta_new,mult=mult,scale_conv=scale_conv)
print('saved cand_v4a; change vs best_3: ||ff1_n-ff1_b3||/||ff1_b3-ff1_o|| = %.2f'%(np.linalg.norm(ff1_n-ff1_b3)/np.linalg.norm(ff1_b3-ff1_o)))
```