The ceiling idea is only partly right: the model doesn't cap hard (p99 of the 6-step forecast is 4.5). But the response to a large last-value position is clearly wrong. At zl of 2.5–3.0 it forecasts about zl+0.2 where the actuals reach 4.3. For zl above 3 it forecasts a collapse, with the 6-step median at 1.5 against an actual median of 5.0. Across zl from 1.5 to 2.5 it covers only about half of the actual rise.

To prioritise, I'll measure where the loss sits. I'll compare model MASE and CRPS against naive and drift forecasts, by group of last-value position, smoothness and context length, and see which groups would gain the most from a better median.

```python
idxs = np.where(okk)[0]
scl = sc[idxs]; yy_ = y[idxs]; qm_ = q[idxs]
DMa = np.array([drift_med(i, 10) for i in idxs])   # drift last-10 median (same helper as before)
NV = np.repeat(last[idxs][:,None], 6, axis=1)
def mase_w(med_): return np.abs(yy_-med_).mean(axis=1)/scl
m_model = mase_w(qm_[:,:,4]); m_naive = mase_w(NV); m_drift = mase_w(DMa)
# crps contribution (per-window ql sums): model, and drift-recentred with model spreads
sp_ = qm_ - qm_[:,:,4:5]
cr_model = wql(qm_, yy_); cr_drift = wql(DMa[:,:,None]+1.5*sp_, yy_)
tot_cr = cr_model.sum()
zl_s = zl1[idxs]; r2_s = r2lin[idxs]; L_s = Lc[idxs]
def report(name, masks):
    print(f'--- {name}: n | share of model CRPS-loss | MASE model / naive / drift10 | CRPS-loss ratio drift-recentred(spread x1.5)/model')
    for lab, m in masks:
        if m.sum()<20: continue
        print(f'{lab:14s} n={m.sum():5d} share={cr_model[m].sum()/tot_cr:5.2f}  MASE {m_model[m].mean():6.2f} {m_naive[m].mean():6.2f} {m_drift[m].mean():6.2f}   crps ratio {cr_drift[m].sum()/cr_model[m].sum():5.2f}')
report('by zl', [(f'zl {a}..{b}', (zl_s>=a)&(zl_s<b)) for a,b in [(-9,0),(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,9)]])
report('by smoothness R2lin', [(f'R2 {a}..{b}', (r2_s>=a)&(r2_s<b)) for a,b in [(-1,0.5),(0.5,0.8),(0.8,0.9),(0.9,0.95),(0.95,1.01)]])
report('by ctx length', [(f'N {a}..{b}', (L_s>=a)&(L_s<=b)) for a,b in [(13,16),(17,20),(21,26),(27,32),(33,40),(41,64),(65,300)]])
```