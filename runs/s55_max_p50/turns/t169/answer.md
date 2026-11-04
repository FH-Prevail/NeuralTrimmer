The oracle I just fitted is flawed. It leaves out the original model's own predicted change, but the feedback design relies on exactly that quantity: the shift is a(c·6·dall minus own 6-step change). That omission is why it falls short of v3b-1 in every bin, so it is not a ceiling. I'll rerun it with the model's own forecast profile (F1..F6, odd quantities) added, both pooled over all context lengths and per bin, to see how much room v3b-1 really has.

```python
Fown = Fo.copy()   # own median change from last value, sigma units (n,6), odd
def feats2(F, Fown, extra=True):
    base = F[:,[0,1,2,3,4,5,6,7]]
    g = np.clip(vol/0.3,0,2)[:,None]
    cols = [base, Fown, g*base[:,[0,3,5]], g*Fown[:,[5]]]
    return np.hstack(cols)
X2 = feats2(Fe, Fown)
def fit_eval(trmask, temask, alpha=10.0, X=X2):
    shift = np.zeros((n,6))
    for hh in range(6):
        r = Ridge(alpha=alpha, fit_intercept=False).fit(X[trmask], Dres[trmask,hh])
        shift[:,hh] = X@r.coef_
    return shift
sel13 = ctx>=13
shift_pool = fit_eval(tr&sel13, te&sel13)
print('POOLED fit (EXPL ctx>=13) -> eval on CONF by bin: orig / v3b1 / oracle-with-own-forecast')
for a,b in [(13,16),(17,20),(21,26),(27,32),(33,48),(49,999),(13,999)]:
    m = te&(ctx>=a)&(ctx<=b)
    co, mo = eval_shift(np.zeros((n,6)), m); cb = crps('v3b1',m); mb_ = mase('v3b1',m)
    cs, ms = eval_shift(shift_pool, m)
    print(f'{a}-{b}: n={m.sum():5d} orig {co:.4f} | v3b1 {100*(cb/co-1):+.1f}% | oracle pooled {100*(cs/co-1):+.1f}% | mase {mo:.3f} / {mb_:.3f} / {ms:.3f}')
print('PER-BIN fit:')
for a,b in [(13,16),(17,20),(21,26),(27,32),(33,48),(49,999)]:
    mbn = (ctx>=a)&(ctx<=b)
    sh = fit_eval(tr&mbn, te&mbn, alpha=10.0)
    m = te&mbn
    co, mo = eval_shift(np.zeros((n,6)), m); cb = crps('v3b1',m)
    cs, ms = eval_shift(sh, m)
    print(f'{a}-{b}: v3b1 {100*(cb/co-1):+.1f}% | oracle per-bin {100*(cs/co-1):+.1f}% | mase {mo:.3f} / {mase("v3b1",m):.3f} / {ms:.3f}')
# gap structure: where does v3b1's shift differ from the oracle's (pooled)? correlation by h on CONF ctx>=13
sb_sig = (qb[:,:,4]-qo[:,:,4])/sig[:,None]
m = te&sel13
for hh in [0,2,5]:
    print('h',hh+1,'corr(v3b1 shift, oracle shift)=%.3f'%np.corrcoef(sb_sig[m,hh], shift_pool[m,hh])[0,1],
          ' std v3b1 %.3f oracle %.3f'%(sb_sig[m,hh].std(), shift_pool[m,hh].std()),
          ' slope v3b1 on oracle %.2f'%((sb_sig[m,hh]*shift_pool[m,hh]).sum()/(shift_pool[m,hh]**2).sum()))
```