The calibration table says three things:

1. The fan is too narrow mainly because the median is still too low at long horizons. The median PIT is 0.49 at h=1 but 0.40 at h=6, and 32% of actuals exceed q90 at h=6. That asymmetry is an up-drift that M4 has beyond what the odd-symmetric flip-averaged forecast can express, so it can't be repaired.
2. The best symmetric widening is ≈1.6 uniformly across volatility bins, with a small length dependence. That is a global knob worth only about 2%, so I'm leaving it aside.
3. The median repair still has room: realized v3a CRPS sits 1–6% above the exact-feature blend in several length bins.

Before designing a v3b, I'll estimate how much a flexible model with exact features could still gain. I'll fit gradient boosting (absolute-error loss) to the residual 6-step change after v3a, with item-grouped 5-fold cross-validation, using features of the context plus v3a's own forecast. The decision rule: if the cross-validated headroom is large, find out which features carry it; if it is small, stop the median work.

```python
# Ceiling of median-correction on top of v3a with a flexible model (grouped 5-fold CV by item): which features matter?
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
def feat2(c):
    L=len(c); u=(c-c.mean())/c.std(); d=np.diff(u)
    mx=u.max(); mn=u.min(); rng=mx-mn
    last5=u[-5:].mean()-u[-1]
    k=min(L,10); t=np.arange(k)-(k-1)/2; o10=(t*u[-k:]).sum()/(t*t).sum()
    k=min(L,32); t=np.arange(k)-(k-1)/2; o32=(t*u[-k:]).sum()/(t*t).sum()
    k=min(L,5); t=np.arange(k)-(k-1)/2; o5=(t*u[-k:]).sum()/(t*t).sum()
    d3=d[-3] if len(d)>=3 else 0
    ac1=np.corrcoef(d[:-1],d[1:])[0,1] if len(d)>3 and d.std()>0 else 0
    return dict(L=L, dall=(u[-1]-u[0])/(L-1), o5=o5, o10=o10, o32=o32, d1=d[-1], d2=d[-2], d3=d3,
                vol=d.std(), mad=np.abs(d).mean(), mx=(mx-u[-1])/rng, mn=(u[-1]-mn)/rng, rng=rng,
                lev=u[-1], last5=last5, fracup=(d>0).mean(), maxjump=np.abs(d).max(), ac1=ac1, curv=o10-o32)
FF = pd.DataFrame([feat2(c) for c in ctxs])
# own forecast (v3a) info in sigma units
for j in range(6): FF[f'Oe{j+1}'] = Me[:,j]
FF['Oe6_o'] = Mo[:,5]
FF['wid1'] = (qe[:,0,8]-qe[:,0,0])/sd; FF['wid6']=(qe[:,5,8]-qe[:,5,0])/sd
print(FF.shape, FF.isna().sum().sum())
tgt = (Y[:,5]-med_e[:,5])/sd      # residual 6-step change after v3a, sigma units
grp = pd.factorize(ids)[0]
pred = np.zeros(N)
gkf = GroupKFold(n_splits=5)
for tr,te in gkf.split(FF, tgt, grp):
    mdl = HistGradientBoostingRegressor(loss='absolute_error', max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0)
    mdl.fit(FF.iloc[tr], tgt[tr]); pred[te]=mdl.predict(FF.iloc[te])
den=np.abs(Y).sum()
for lam in [0,0.5,1.0]:
    sh = lam*pred[:,None]*(H/6)*sd[:,None]
    print(f'GBM lam={lam}: CRPS', round(crps_fan(qe, med_e+sh, med_e, Y).sum()/den,4))
cv = Fd.split.values=='CONF'
for lam in [0,1.0]:
    sh = lam*pred[:,None]*(H/6)*sd[:,None]
    print('CONF only lam',lam, round(crps_fan(qe[cv], (med_e+sh)[cv], med_e[cv], Y[cv]).sum()/np.abs(Y[cv]).sum(),4))
```