The split by full series length shows the long-context harm is real but messy. By full series length, λ=1 is about right up to 47, 0.5-0.75 is best for 48-59, 0.5 or less for 70-99, and nothing helps above 100. Lengths 55-59 behave differently from 60-69, so the effect is partly domain-dependent, not a clean function of length. A perfect length gate would be worth about -3.4% CRPS and -5.5% MASE on the ctx≥41 windows, but those are only about 17% of the evaluation, so it's about 0.5-0.9% overall. That is real but small, and hard to implement faithfully.

One implementable gate is a soft threshold. A neuron pair with a negative offset passes only large decoded shifts and zeroes small ones, and noise-dominated long windows have small shifts. Before engineering it, I'll test its value offline on the realized shifts: shrink each window's whole shift by max(0, 1 - τ/|s6|) for several τ, on both the short and long windows.

```python
def shrunk_eval(W, m, tau, mode='soft', lam=1.0):
    s6 = (W['qe'][:,5,4]-W['qo'][:,5,4])/W['sig']
    if mode=='soft':
        f = np.maximum(0, 1 - tau/np.maximum(np.abs(s6),1e-9))
    else:
        f = np.ones_like(s6)
    q = W['qo'] + (lam*f)[:,None,None]*(W['qe']-W['qo'])
    q = np.where(W['pos'][:,None,None], np.maximum(q,0), q)
    ql = ql_win(q, W['y']); cr = ql[m].sum()/W['absy'][m].sum(); ms = (np.abs(W['y']-q[:,:,4]).mean(1)/W['scl'])[m].mean()
    return cr, ms
# windows for the test: fwd_11 ctx>=13 + fwd_14 all (pooled), by ctx bins; baseline tau=0
WQ = pool(W14, W11, ctx>=13)       # fwd_14 + fwd_11(ctx>=13)
WQ['src'] = np.concatenate([np.ones(len(W14['ids'])), np.zeros((ctx>=13).sum())])
bins3 = [(13,20,'src0'),(21,32,'src0'),(33,40,'src0'),(41,56,'all'),(57,80,'all'),(81,999,'all')]
print('soft-threshold tau (sigma units on the h=6 shift): CRPS / MASE relative to tau=0')
for a,b,sr in bins3:
    m = (WQ['ctx']>=a)&(WQ['ctx']<=b)
    if sr=='src0': m = m&(WQ['src']==0)
    base = shrunk_eval(WQ, m, 0.0)
    row = []
    for tau in [0.1,0.2,0.3,0.45,0.6]:
        c_,s_ = shrunk_eval(WQ, m, tau); row.append(f'{100*(c_/base[0]-1):+.1f}/{100*(s_/base[1]-1):+.1f}')
    print(f'ctx {a}-{b} n={m.sum():5d}:', row)
# also: how the realized shift magnitude |s6| is distributed by bin (to see noise floor)
for a,b,sr in bins3:
    m = (WQ['ctx']>=a)&(WQ['ctx']<=b)
    if sr=='src0': m = m&(WQ['src']==0)
    s6 = np.abs((WQ['qe'][m,5,4]-WQ['qo'][m,5,4])/WQ['sig'][m])
    print(f'ctx {a}-{b}: |shift6| quantiles 25/50/75/90:', np.round(np.quantile(s6,[.25,.5,.75,.9]),2))
```