The simulation reproduces the long-context failure on new held-out items: for L > 60 confirm windows, the original has CRPS 0.0636 / MASE 6.33, and the v3b-1 decode makes them 0.0709 / 7.13, while short confirm windows improve from 0.1346 to 0.1126. The decode targets rely on whole-context drift (`dall6`), which means something different for 100-value contexts than for 25-value ones.

To see how the optimal combination changes with context length, I'll fit exact-feature Huber combinations (own change O6, dall6, s5, s10, s32, lev, mnmx) separately per length bin on explore windows and evaluate each on the confirm windows of the same bin.

```python
# Length dependence of the optimal combination (exact features, Huber per length bin, EXPL fit -> CONF eval), incl. long windows
exact_cols = ['O6','dall6','s5','s10','s32','lev','mnmx']
tgt6_L = (Y_L[:,5]-fq_L[:,5,4])/sdL1
lbins = [(13,20),(21,32),(33,40),(41,60),(61,100),(101,300)]
rows=[]; coefs={}
for lo,hi in lbins:
    inb = (Lv>=lo)&(Lv<=hi)
    ie = np.where(inb&(D_L.split=='EXPL').values)[0]; ic = np.where(inb&(D_L.split=='CONF').values)[0]
    Xe = FD_L.loc[ie, exact_cols].values; Xc_ = FD_L.loc[ic, exact_cols].values
    s_ = Xe.std(0)+1e-9
    hm = HuberRegressor(epsilon=1.35, alpha=1e-2, fit_intercept=False, max_iter=2000).fit(Xe/s_, tgt6_L[ie])
    cf = hm.coef_/s_; coefs[(lo,hi)] = cf
    S_c = Xc_@cf
    c0,m0 = sim_eval(ic, np.zeros(len(ic))); c1,m1 = sim_eval(ic, S_c)
    # fixed-profile v3a-like exact blend: a=.65,c=1.8 with exact features
    S_v3a_ex = 0.65*(1.8*FD_L.loc[ic,'dall6'].values - FD_L.loc[ic,'O6'].values)
    c2,m2 = sim_eval(ic, S_v3a_ex*(gam[-1]/0.88))
    rows.append((f'{lo}-{hi}', len(ie), len(ic), c0, c1, c2, m0, m1, m2))
print(pd.DataFrame(rows, columns=['L','nEXPL','nCONF','crps_orig','crps_fitbin','crps_v3a_exact','mase_orig','mase_fitbin','mase_v3a_exact']).round(4).to_string())
print(pd.DataFrame(coefs, index=exact_cols).T.round(2).to_string())
```