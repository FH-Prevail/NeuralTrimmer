At lam = .7 the full 18,000-window numbers are CRPS .11182 and MASE 3.104, against .11204 and 3.096 at .85, so they are essentially equal in aggregate. The decision needs the clean-HOLD and length-mix numbers, so I'm computing those now.

```python
eval_variant(39, 'v5 at lam 0.7')
Qv7 = load_pass(39)
# per-origin and per-category HOLD comparison v5(.85) vs .7 : paired difference of CRPS and MASE with se (HOLD, L>=13)
def paired(Qa, Qb, m):
    la = qloss(Qa,Y).sum((1,2))/9; lb = qloss(Qb,Y).sum((1,2))/9; w_ = absy[m]
    Ra, Rb = la[m].sum()/w_.sum(), lb[m].sum()/w_.sum()
    d_i = (lb[m]-la[m]) - (Rb-Ra)*w_; se = np.sqrt((d_i**2).sum())/w_.sum()
    dm = ((np.abs(Y-Qb[:,:,4]).mean(1)-np.abs(Y-Qa[:,:,4]).mean(1))/sc)[m]
    return 100*(Rb/Ra-1), 100*se/Ra, 100*dm.mean()/((np.abs(Y-Qa[:,:,4]).mean(1)/sc)[m].mean()), 100*dm.std(ddof=1)/np.sqrt(m.sum())/((np.abs(Y-Qa[:,:,4]).mean(1)/sc)[m].mean())
for nm,m in [('HOLD L>=13', ok&hold), ('nonHOLD L>=13', ok&~hold), ('all L>=13', ok)]:
    r = paired(Qe, Qv7, m); print(f"{nm:15s} lam .7 minus .85: CRPS {r[0]:+.2f}% (se {r[1]:.2f}), MASE {r[2]:+.2f}% (se {r[3]:.2f})")
# length-mix weighted comparison on HOLD for lam .5/.7/.85/1.2 using real passes
Qs = {'0.5': load_pass(36), '0.7': Qv7, '0.85': Qe, '1.2': load_pass(37)}
for nm,m in [('HOLD', ok&hold), ('nonHOLD', ok&~hold), ('all', ok)]:
    w = weights_for(m); c0,m0 = metrics(Qo,m,w); cu0,mu0 = metrics(Qo,m)
    print(nm, 'len-mix CRPS%/MASE% | unweighted CRPS%/MASE%:', ' ; '.join(f"lam {k}: {100*(metrics(Q,m,w)[0]/c0-1):+.2f}/{100*(metrics(Q,m,w)[1]/m0-1):+.2f} | {100*(metrics(Q,m)[0]/cu0-1):+.2f}/{100*(metrics(Q,m)[1]/mu0-1):+.2f}" for k,Q in Qs.items()))
```