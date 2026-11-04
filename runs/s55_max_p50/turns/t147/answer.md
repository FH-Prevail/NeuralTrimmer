My reconstruction reaches only cos 0.69 with the saved `dnat`, so the old construction differed in details I can't recover. For a single pattern I'll keep reusing the validated `dnat` (known realized profile, corr .97), and only build new patterns once I can measure their realized response with a forward pass.

That gives a clean first step, v3b-1:

- keep the `dnat` pattern and the 984/316 pair;
- replace the decoded scalar with the gated, h-augmented level-2 combination (the "H" set), which the simulation puts at about −2% against v3a.

First I'll tune the ridge strengths for the x-part and the h-part with the simulated level-2 CRPS as the objective, on out-of-fold EXPL and fit-on-EXPL CONF.

```python
# Tune ridge strengths (lam_x, lam_h) for the H-set level-2 design (sim CRPS: EXPL oof + CONF)
def level2_eval(oofM, cfM, cols=tnames):
    ci=[tnames.index(c) for c in cols]
    S_oof=np.zeros(len(ex_idx))
    for tr,tt in GroupKFold(n_splits=5).split(ex_idx, groups=grp_d[ex_idx]):
        coef,_=fit_l2(cols, tr, oofM, yex); S_oof[tt]=oofM[tt][:,ci]@coef
    coef,_=fit_l2(cols, np.arange(len(ex_idx)), oofM, yex); S_cf=cfM[:,ci]@coef
    return sim_crps(ex_idx,S_oof), sim_crps(cf_idx,S_cf), coef
res=[]
for lx in [30.0, 100.0, 300.0]:
    for lh in [100.0, 300.0, 1000.0, 3000.0]:
        o_, c_, _ = run_decode(True, lx, lh)
        e_, f_, _ = level2_eval(o_, c_)
        res.append((lx, lh, round(e_,4), round(f_,4)))
        print(res[-1], flush=True)
```