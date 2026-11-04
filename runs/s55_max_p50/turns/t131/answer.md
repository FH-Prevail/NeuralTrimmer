Two results:

- Amplifying v3a's shift only hurts (λ=0.1 gives 0.1184 against 0.1177), so its overall strength is already about right.
- The implementable ceiling, with flip-symmetrized (odd) corrections, is −5.5% against v3a. It is spread over redundant groups, and the model's own forecast carries the most (dropping "own" costs 2.0%).

I'll now see how much of that a model made only of the odd quantities the network can produce (a linear function of odd features, optionally gated by even ones such as volatility and length) captures. Linear odd features are automatically odd. The tiers are: linear in drift/own features, plus last moves and range, plus gating interactions.

```python
# Odd-linear models (Huber) with/without gating interactions, grouped CV, CRPS vs v3a
FF['mnmx'] = FF['mn']-FF['mx']; FF['fu'] = FF['fracup']-0.5
odd_core = ['Oe6','dall','Oe6_o']
odd_drift = odd_core+['o5','o10','o32','curv']
odd_last = odd_drift+['d1','d2','d3','last5']
odd_all = odd_last+['lev','mnmx','fu','Oe1','Oe3']
def design(cols, gating):
    X = FF[cols].copy()
    if gating:
        v = FF['vol'].values; invL = 1.0/FF['L'].values; lL=np.log(FF['L'].values)
        for c in cols:
            X[c+'*vol'] = FF[c]*v
            X[c+'*lnL'] = FF[c]*lL
            X[c+'*mad'] = FF[c]*FF['mad']
    return X
def cv_huber(X, eps=1.35, alpha=1e-2):
    pr=np.zeros(N); Xv=X.values
    for tr,te in GroupKFold(n_splits=5).split(Xv, tgt, grp):
        # odd model: no intercept; scale columns only (no centering) to keep oddness
        s = Xv[tr].std(axis=0)+1e-9
        hm = HuberRegressor(epsilon=eps, alpha=alpha, fit_intercept=False, max_iter=500).fit(Xv[tr]/s, tgt[tr])
        pr[te] = hm.predict(Xv[te]/s)
    sh = pr[:,None]*(H/6)*sd[:,None]
    return pr, crps_fan(qe, med_e+sh, med_e, Y).sum()/den
for name, cols in [('core',odd_core),('drift',odd_drift),('last',odd_last),('all',odd_all)]:
    for gt in [False, True]:
        pr, cc = cv_huber(design(cols, gt))
        print(f'{name:6s} gating={gt!s:5s} CRPS {cc:.4f} ({100*(cc/0.11766-1):+.1f}% vs v3a)')
```