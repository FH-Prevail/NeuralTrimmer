Most features match the first window exactly:
- Basic statistics: `sd`, `mu`, `lastv`, `madraw`, `mad`, `vol`, `dall6` = 6·mean(Δu), `d1..d3` = the last three diffs, and `lev` = u[-1].
- `lnLc` = log(L/25) and `hL` = max(0, ln(L/40)); the `hL` hinge is inferred from the max of 1.917 at L = 272.
- Regularity and interactions: `dn` = |mean Δu| / mean|Δu| and the gated products.

The unknown columns are the slopes (`s5`, `s10`, `s32`), `curv6`, `last5`, `mnmx`, `fu` and the model-dependent `O6`, `O3`, `O1`. I'll test several candidate formulas for these against F_v4 over the first 3,000 windows. If one variant matches to about 1e-3 I'll use it. Otherwise I'll keep my own definitions and refit the oracle, which only needs a reasonable low-dimensional gated feature set.

```python
# Test candidate formulas for the unknown F_v4 columns on first 3000 windows.
nT = 3000
cand = {k:[] for k in ['s5a','s10a','s32a','s5b','s10b','s32b','last5a','last5b','last5c','mn_a','mn_b','mn_c','mn_d','fu_a','fu_b','fu_c','fu_d','O6','O3','O1',
                       'cv_a','cv_b','cv_c','cv_d','cv_e','cv_f','cv_g','cv_h']}
def ols_slope(v):
    t = np.arange(len(v)) - (len(v)-1)/2; return (t@(v-v.mean()))/(t@t)
for i in range(nT):
    s,o = W6.item_s.iloc[i], int(W6.origin.iloc[i]); h_=hist.loc[s]; c = h_[:len(h_)-o]
    mu_, sd_ = c.mean(), c.std(); u=(c-mu_)/sd_; du=np.diff(u); L=len(c)
    cand['s5a'].append(6*ols_slope(u[-5:])); cand['s10a'].append(6*ols_slope(u[-10:])); cand['s32a'].append(6*ols_slope(u[-32:]))
    cand['s5b'].append(ols_slope(u[-5:])*5); cand['s10b'].append(ols_slope(u[-10:])*10); cand['s32b'].append(ols_slope(u[-32:])*min(32,L))
    cand['last5a'].append(6*du[-5:].mean()); cand['last5b'].append(du[-5:].sum()); cand['last5c'].append(u[-1]-u[-5])
    rng = u.max()-u.min()
    cand['mn_a'].append(2*(u[-1]-u.min())/rng-1); r10=u[-10:]; cand['mn_b'].append(2*(u[-1]-r10.min())/(r10.max()-r10.min()+1e-12)-1)
    cand['mn_c'].append(2*(u[-1]-u.min())/(rng)-1 if False else (u[-1]-u.min())/rng); cand['mn_d'].append(((u[-1]>=u.max()-1e-9)*1.0)-((u[-1]<=u.min()+1e-9)*1.0))
    cand['fu_a'].append(np.sign(du).mean()); cand['fu_b'].append(np.sign(du[-10:]).mean()); cand['fu_c'].append(np.sign(du[-5:]).mean()); cand['fu_d'].append(((du>0).mean()-(du<0).mean()))
    cand['O6'].append((Q6[i,5,4]-c[-1])/sd_); cand['O3'].append((Q6[i,2,4]-c[-1])/sd_); cand['O1'].append((Q6[i,0,4]-c[-1])/sd_)
    # curvature candidates
    d5 = du[-5:].mean(); d10 = du[-10:-5].mean() if L>=11 else np.nan
    cand['cv_a'].append(6*(d5-d10)); cand['cv_b'].append(6*(du[-5:].mean()-du.mean())); cand['cv_c'].append(u[-1]-2*u[-6]+u[-11] if L>=11 else np.nan)
    cand['cv_d'].append(6*(du[-3:].mean()-du[:-3].mean())); cand['cv_e'].append((u[-1]-2*u[-4]+u[-7]))
    tt=np.arange(min(L,10))-(min(L,10)-1)/2; v=u[-10:]; A=np.vstack([np.ones_like(tt),tt,tt**2]).T; cf=np.linalg.lstsq(A,v,rcond=None)[0]; cand['cv_f'].append(cf[2]*36)
    tt=np.arange(L)-(L-1)/2; A=np.vstack([np.ones_like(tt),tt,tt**2]).T; cf=np.linalg.lstsq(A,u,rcond=None)[0]; cand['cv_g'].append(cf[2]*36); cand['cv_h'].append(s10-s32 if False else 6*(ols_slope(u[-10:])-ols_slope(u)))
tgt = {'s5a':'s5','s10a':'s10','s32a':'s32','s5b':'s5','s10b':'s10','s32b':'s32','last5a':'last5','last5b':'last5','last5c':'last5','mn_a':'mnmx','mn_b':'mnmx','mn_c':'mnmx','mn_d':'mnmx',
       'fu_a':'fu','fu_b':'fu','fu_c':'fu','fu_d':'fu','O6':'O6','O3':'O3','O1':'O1'}
for k in cand:
    col = tgt.get(k,'curv6'); v = np.array(cand[k],float); ref = F4[col].values[:nT]; ok = np.isfinite(v)
    print(f'{k:7s} -> {col:6s} max|err| {np.nanmax(np.abs(v[ok]-ref[ok])):9.4f}  median|err| {np.nanmedian(np.abs(v[ok]-ref[ok])):8.5f}  corr {np.corrcoef(v[ok],ref[ok])[0,1]:.4f}')
```