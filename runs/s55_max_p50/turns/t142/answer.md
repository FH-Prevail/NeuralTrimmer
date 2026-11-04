Adding the hidden activations helps a lot. Held-out R² for the model's own change O6 goes from 0.85 to 0.93 and for dall6 from 0.89 to 0.92, and the gated products gain 3–10 points. Next I'll rerun the level-2 simulation with the h-augmented decodes, using the same feature subsets as before, to see how much of the CRPS gap to the exact-feature ceiling this closes.

```python
# Level-2 sim with h-augmented decodes (same subsets as before); also v3a-style (a,c) with better decode
S_v3aH = (gam[-1]/0.88)*0.65*(1.8*oofH[:,i_d]-oofH[:,i_O]); S_v3aH_cf=(gam[-1]/0.88)*0.65*(1.8*cfH[:,i_d]-cfH[:,i_O])
print('v3a-style sim with x+h decode: EXPL', round(sim_crps(ex_idx,S_v3aH),4), 'CONF', round(sim_crps(cf_idx,S_v3aH_cf),4), ' (x only: .1142/.1139)')
def eval_sets(oofM, cfM, sets):
    rows=[]
    for nm,cols in sets.items():
        ci=[tnames.index(c) for c in cols]
        S_oof=np.zeros(len(ex_idx))
        for tr,tt in GroupKFold(n_splits=5).split(ex_idx, groups=grp_d[ex_idx]):
            coef,_=fit_l2(cols, tr, oofM, yex); S_oof[tt]=oofM[tt][:,ci]@coef
        coef,_=fit_l2(cols, np.arange(len(ex_idx)), oofM, yex); S_cf=cfM[:,ci]@coef
        rows.append((nm, sim_crps(ex_idx,S_oof), sim_crps(cf_idx,S_cf), coef.round(2)))
    return rows
rowsH = eval_sets(oofH, cfH, sets)
for nm,a_,b_,cf_ in rowsH: print(f'{nm:26s} EXPL {a_:.4f} CONF {b_:.4f}   coef {cf_[:6]}')
```