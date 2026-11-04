A flexible correction on top of v3a has real headroom. With item-grouped 5-fold cross-validation it lowers CRPS from 0.1177 to 0.1095 (−7.0%), and from 0.1195 to 0.1127 on the confirm half. Before choosing which parts to implement, I need to know what carries the gain: drift, last moves, range position, volatility/length gating, or the model's own forecast. I'll run a feature-group ablation (all groups, each group removed, each group alone) and a linear (Huber/LAD-like) baseline with the same features, to see whether the gain is nonlinear or mostly linear.

```python
# Which feature groups carry the GBM headroom? ablation (drop group / only group) + linear baseline, grouped 5-fold CV
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
FF = FF.fillna(0.0)
groups = {
 'drift':['dall','o5','o10','o32','curv'],
 'last':['d1','d2','d3','last5'],
 'range':['mx','mn','rng','lev'],
 'gate':['L','vol','mad','fracup','maxjump','ac1'],
 'own':['Oe1','Oe2','Oe3','Oe4','Oe5','Oe6','Oe6_o','wid1','wid6'],
}
def cv_gbm(cols, n_iter=150):
    pred = np.zeros(N)
    for tr,te in GroupKFold(n_splits=5).split(FF, tgt, grp):
        m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=n_iter, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0)
        m.fit(FF.iloc[tr][cols], tgt[tr]); pred[te]=m.predict(FF.iloc[te][cols])
    sh = pred[:,None]*(H/6)*sd[:,None]
    return pred, crps_fan(qe, med_e+sh, med_e, Y).sum()/den
allc = sum(groups.values(), [])
out=[]
p_all, c_all = cv_gbm(allc); out.append(('ALL', c_all))
for g in groups:
    cols=[c for c in allc if c not in groups[g]]
    out.append((f'drop {g}', cv_gbm(cols)[1]))
for g in groups:
    out.append((f'only {g}', cv_gbm(groups[g])[1]))
for k,v in out: print(f'{k:14s} {v:.4f}  ({100*(v/0.11766-1):+.1f}% vs v3a)')
# linear baseline (Huber) on all features, grouped CV
predl=np.zeros(N)
for tr,te in GroupKFold(n_splits=5).split(FF, tgt, grp):
    sc=StandardScaler().fit(FF.iloc[tr][allc]); 
    hm=HuberRegressor(epsilon=1.2, alpha=1e-3, max_iter=300).fit(sc.transform(FF.iloc[tr][allc]), tgt[tr])
    predl[te]=hm.predict(sc.transform(FF.iloc[te][allc]))
sh = predl[:,None]*(H/6)*sd[:,None]
print('Huber linear all feats', round(crps_fan(qe, med_e+sh, med_e, Y).sum()/den,4))
```