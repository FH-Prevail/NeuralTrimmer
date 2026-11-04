The final-residual direction predicts the model's 6-step normalized change with held-out R² = 0.85. The head is close to linear in this quantity, and |β| = 0.42 means about 2.4 units of residual along the readout direction move the forecast by 1σ, only ~3% of the residual's norm of 77. That is a strong lever. Now I'll attribute: for each attention and MLP output, compute its projection on the readout direction, and compare monotone against noisy up-trends in contribution per unit of context slope.

```python
import numpy as np, pandas as pd
# contributions of each sublayer along beta (pass-averaged with odd symmetry: pass0 as is, pass1 negated)
def proj(a):  # a: (4096,2,1280) -> (4096,2) 
    return np.einsum('npd,d->np', a.astype(np.float64), beta)
contrib = {}
contrib['tok'] = proj(Lr[0])
for l in range(20):
    contrib[f'A{l}'] = proj(At[l])
    contrib[f'M{l}'] = proj(Lr[l+1]-Lr[l]-At[l])
names_ = list(contrib.keys())
cs = np.stack([ (contrib[k][:,0]-contrib[k][:,1])/2 for k in names_ ],1)   # odd part, (4096, 41)
tot = cs.sum(1)
print('sum of odd contributions vs readout of r_20 (odd part): corr', np.corrcoef(tot[ok2], ((proj(Lr[20])[:,0]-proj(Lr[20])[:,1])/2)[ok2])[0,1])
dn2 = np.where(W.scale.values[i2]>0, W.dall.values[i2]/np.where(W.scale.values[i2]>0,W.scale.values[i2],1), 0)
ns2 = W.ns.values[i2]
Lw2 = W.L.values[i2]
clean = ok2 & (dn2>=0.98) & (ns2>0.03)
noisy = ok2 & (dn2>=0.45) & (dn2<0.9) & (ns2>0.03)
print('n clean', clean.sum(), ' n noisy', noisy.sum(), ' mean ns clean/noisy', ns2[clean].mean().round(3), ns2[noisy].mean().round(3))
def pu(mask): # per-unit-slope contribution: regress contribution on ns through origin
    out=[]
    for j in range(cs.shape[1]):
        out.append((cs[mask,j]*ns2[mask]).sum()/(ns2[mask]**2).sum())
    return np.array(out)
pc_, pn_ = pu(clean), pu(noisy)
df_ = pd.DataFrame({'layer':names_,'per_unit_slope_clean':pc_,'per_unit_slope_noisy':pn_})
df_['gap']=df_.per_unit_slope_noisy-df_.per_unit_slope_clean
print(df_.round(2).to_string())
print('totals: clean', pc_.sum().round(2), ' noisy', pn_.sum().round(2))
```