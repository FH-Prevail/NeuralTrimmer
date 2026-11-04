Held-out flip-averaged R² of the decodes: the 10-value slope s10 reads at 0.92 and the level `lev` at 0.94, both better than the whole-context drift dall6 at 0.88. The model's own O6 is 0.82–0.85, last moves d1–d3 0.47–0.69, and the gated products 0.65–0.83. Next I'll fit the level-2 Huber combination on the decoded values for growing feature subsets, with item-grouped cross-validation on EXPL and a fit-on-EXPL, apply-to-CONF check. The CRPS comes from translating the original fan, with the realized-shift profile γ_h/γ_6 as measured for these edits. A v3a-style baseline (a=0.65, c=1.8) is evaluated the same way.

```python
# Level-2 combination on decoded features: CRPS sim (translate original fan) for subsets; EXPL (grouped CV) and CONF
gam = np.array(ing['gam']); prof = (np.arange(1,7)/6)*(gam/gam[-1])      # realized profile relative to 6-step shift
sd_d = np.where(sdd>0, sdd, 1.0)
tgt2 = (Yd[:,5]-fq[:,5,4])/sd_d          # 6-step residual vs ORIGINAL median, sigma units
def sim_crps(idx, S6):
    shift = S6[:,None]*prof[None,:]*sd_d[idx][:,None]
    q = fq[idx] + shift[:,:,None]
    return crps_w(q, Yd[idx]).sum()/np.abs(Yd[idx]).sum()
ex_pos = {j:i for i,j in enumerate(ex_idx)}; 
def fit_l2(cols, idx_fit_rows, X_all, y, eps=1.35, alpha=1e-2):
    ci=[tnames.index(c) for c in cols]; Xf=X_all[idx_fit_rows][:,ci]; s=Xf.std(0)+1e-9
    hm=HuberRegressor(epsilon=eps, alpha=alpha, fit_intercept=False, max_iter=2000).fit(Xf/s, y[idx_fit_rows])
    return hm.coef_/s, ci
yex = tgt2[ex_idx]; ycf = tgt2[cf_idx]
orig_ex = sim_crps(ex_idx, np.zeros(len(ex_idx))); orig_cf = sim_crps(cf_idx, np.zeros(len(cf_idx)))
print('original (no shift) EXPL', round(orig_ex,4), 'CONF', round(orig_cf,4))
# v3a-style baseline
i_d=tnames.index('dall6'); i_O=tnames.index('O6')
S_v3a = (gam[-1]/0.88)*0.65*(1.8*oof[:,i_d]-oof[:,i_O]); S_v3a_cf=(gam[-1]/0.88)*0.65*(1.8*cfp[:,i_d]-cfp[:,i_O])
print('v3a-style sim: EXPL', round(sim_crps(ex_idx,S_v3a),4), 'CONF', round(sim_crps(cf_idx,S_v3a_cf),4))
sets = {
 'B dall6,O6':['dall6','O6'],
 'C s10,O6':['s10','O6'],
 'D dall6,s10,s32,O6,O3':['dall6','s10','s32','O6','O3'],
 'E D+lev,mnmx':['dall6','s10','s32','O6','O3','lev','mnmx'],
 'F E+s5,curv6,last5,fu':['dall6','s10','s32','O6','O3','lev','mnmx','s5','curv6','last5','fu'],
 'G F+d1,d2,d3':['dall6','s10','s32','O6','O3','lev','mnmx','s5','curv6','last5','fu','d1','d2','d3'],
 'H G+gated':tnames,
}
rows=[]
for nm,cols in sets.items():
    ci=[tnames.index(c) for c in cols]
    # grouped CV for level-2 on EXPL
    S_oof=np.zeros(len(ex_idx))
    for tr,tt in GroupKFold(n_splits=5).split(ex_idx, groups=grp_d[ex_idx]):
        coef,_=fit_l2(cols, tr, oof, yex); S_oof[tt]=oof[tt][:,ci]@coef
    coef,_=fit_l2(cols, np.arange(len(ex_idx)), oof, yex); S_cf=cfp[:,ci]@coef
    rows.append((nm, sim_crps(ex_idx,S_oof), sim_crps(cf_idx,S_cf)))
print(pd.DataFrame(rows, columns=['set','EXPL_oofL2','CONF']).round(4).to_string())
```