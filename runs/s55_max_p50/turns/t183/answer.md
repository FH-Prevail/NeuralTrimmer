The construction is now exact, and every relation holds to about 1e-7:

- ff0 rows: 984 = +rho_x, 316 = -rho_x.
- ff1 columns: 984 = +f·ω_u, 316 = -f·ω_u, with f = 0.18939.
- Non-pair columns get the rank-1 update f·ω_u·β_full^T.

So the added MLP output is Δ = f·ω_u·(ρ_x·x_n + β_full·h). I can therefore refit the decoder side alone and keep this output pathway.

Before deciding what to refit, I need to know whether the long-context harm comes from decode noise or from the design itself, meaning the target a·(c·6dall - O6) is wrong for long series even when decoded perfectly. I'll test this offline by applying the exact designed shift (profile h/6, no noise) to the original fans and looking at the dose-response by context bin.

```python
def exact_shift_eval(W, m, lam, T, prof=np.arange(1,7)/6.0):
    q = W['qo'] + (lam*T[:,None]*prof[None,:]*W['sig'][:,None])[:,:,None]
    q = np.where(W['pos'][:,None,None], np.maximum(q,0), q)
    ql = ql_win(q, W['y']); cr = ql[m].sum()/W['absy'][m].sum(); ms = (np.abs(W['y']-q[:,:,4]).mean(1)/W['scl'])[m].mean()
    return cr, ms
Tex = 0.65*(1.8*6*WQ['dall'] - (WQ['qo'][:,5,4]-WQ['last'])/WQ['sig'])
print('EXACT designed shift (v3a target, profile h/6) dose-response vs lam=0: CRPS% / MASE%  [lam=.5, 1.0, 1.5] ; and REALIZED v3b1 shift for comparison')
for a,b,sr in [(13,20,'src0'),(21,32,'src0'),(33,40,'src0'),(41,56,'all'),(57,80,'all'),(81,999,'all')]:
    m = (WQ['ctx']>=a)&(WQ['ctx']<=b)
    if sr=='src0': m = m&(WQ['src']==0)
    base = exact_shift_eval(WQ, m, 0.0, Tex)
    ex = [exact_shift_eval(WQ, m, l, Tex) for l in (0.5,1.0,1.5)]
    rl = lam_curve(WQ, m, [0.5,1.0])
    print(f'ctx {a}-{b} n={m.sum():5d} | exact: ' + ' '.join(f'{100*(c/base[0]-1):+.1f}/{100*(s/base[1]-1):+.1f}' for c,s in ex) +
          ' | realized: ' + ' '.join(f'{100*(c/base[0]-1):+.1f}/{100*(s/base[1]-1):+.1f}' for _,c,s in rl))
# exact designed shift using only the own-forecast-free, drift-only target (6*dall*c) at long ctx for comparison: what drift multiple c is best at long ctx?
print('drift-only exact shift (c*6*dall*prof) lam=c best by bin (CRPS%):')
for a,b,sr in [(21,32,'src0'),(33,40,'src0'),(41,56,'all'),(57,80,'all'),(81,999,'all')]:
    m = (WQ['ctx']>=a)&(WQ['ctx']<=b)
    if sr=='src0': m = m&(WQ['src']==0)
    base = exact_shift_eval(WQ, m, 0.0, np.zeros(len(m)))
    row=[]
    for c in (0.5,1.0,1.5):
        cc,ss = exact_shift_eval(WQ, m, 1.0, c*6*WQ['dall'] - (WQ['qo'][:,5,4]-WQ['last'])/WQ['sig']); row.append(f'c={c}: {100*(cc/base[0]-1):+.1f}/{100*(ss/base[1]-1):+.1f}')
    print(f'ctx {a}-{b}:', row)
```