Two points. First, v3a's own forecast shape and widths are the strongest feature group (dropping them costs about 2%), which suggests part of the headroom is simply that v3a still extrapolates too little. Second, the GBM did not respect flip symmetry: the forecast pipeline averages x and −x, so only an odd correction can survive, and a tree model can use asymmetric rules (for example "series ended at its maximum → shift up") that the pipeline cancels. I'll redo the ceiling honestly: augment training with sign-flipped copies, predict the odd part (f(x) − f(−x))/2, and also test the simplest candidate, amplifying v3a's extrapolation by 1+λ.

```python
# (1) simple amplification of v3a's shift; (2) flip-symmetrised GBM ceiling (odd corrections only)
for lam in [0,0.1,0.2,0.3,0.4,0.5]:
    m_new = last[:,None] + (1+lam)*(med_e-last[:,None])
    print('amp', lam, round(crps_fan(qe, m_new, med_e, Y).sum()/den,4), end=' | ')
print()
def flip_feats(df):
    g = df.copy()
    for c in ['dall','o5','o10','o32','curv','d1','d2','d3','last5','lev','Oe1','Oe2','Oe3','Oe4','Oe5','Oe6','Oe6_o']:
        g[c] = -df[c]
    g['mx'], g['mn'] = df['mn'].values, df['mx'].values
    g['fracup'] = 1-df['fracup']
    return g
FFf = flip_feats(FF)
def cv_gbm_odd(cols, n_iter=150, seed=0):
    pred = np.zeros(N)
    for tr,te in GroupKFold(n_splits=5).split(FF, tgt, grp):
        Xtr = pd.concat([FF.iloc[tr][cols], FFf.iloc[tr][cols]]); ytr = np.concatenate([tgt[tr], -tgt[tr]])
        m = HistGradientBoostingRegressor(loss='absolute_error', max_iter=n_iter, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=60, l2_regularization=1.0, random_state=seed)
        m.fit(Xtr, ytr)
        pred[te] = 0.5*(m.predict(FF.iloc[te][cols]) - m.predict(FFf.iloc[te][cols]))
    sh = pred[:,None]*(H/6)*sd[:,None]
    return pred, crps_fan(qe, med_e+sh, med_e, Y).sum()/den
out=[]
p_odd, c = cv_gbm_odd(allc); out.append(('ODD ALL', c))
for g in groups:
    out.append((f'ODD drop {g}', cv_gbm_odd([c for c in allc if c not in groups[g]])[1]))
for g in ['own','drift','last']:
    out.append((f'ODD only {g}', cv_gbm_odd(groups[g])[1]))
for k,v in out: print(f'{k:16s} {v:.4f}  ({100*(v/0.11766-1):+.1f}% vs v3a)')
```