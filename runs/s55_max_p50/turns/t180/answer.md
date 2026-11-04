The dose-response shows the edit's optimal strength falls with context length. λ≈1 is best up to context 40 (CRPS -16.4%). Around 41-56 the optimum is λ≈0.5 to 0.75, and above 80 any λ>0 hurts. The residual noise of the realized shift stays near 0.3 to 0.37 std units at every length, while the designed signal shrinks, which is consistent with decode noise dominating on long windows.

One caveat: contexts 41-56 pool two different populations. Windows from series of length 47 to 55 (fwd_11) are not the same as windows from series of length 55 or more (fwd_14). I'll split the dose-response by source and by the series' full length before trusting a gate. I'll also compute the gain a smooth λ(L) schedule would give on the origin-0 length distribution, assuming perfect gating, to bound what the fix is worth.

```python
full_len = {k: len(v) for k,v in hist.items()}
WP['flen'] = np.array([full_len[str(s)] for s in WP['ids']])
WP['src'] = np.concatenate([np.ones(len(W14['ids'])), np.zeros(m11.sum())])   # 1 = fwd_14 (items len>=55), 0 = fwd_11
lams2 = [0,0.5,0.75,1.0]
print('ctx 41-56 split by series full length: n | CRPS% for lam=.5,.75,1 (rel lam=0) | MASE%')
for lab, mfun in [('src fwd_11 (len<=63)', lambda W: W['src']==0), ('src fwd_14', lambda W: W['src']==1),
                  ('flen 47-59', lambda W: (W['flen']>=47)&(W['flen']<=59)), ('flen 60-69', lambda W: (W['flen']>=60)&(W['flen']<=69)),
                  ('flen 70-99', lambda W: (W['flen']>=70)&(W['flen']<=99)), ('flen>=100', lambda W: W['flen']>=100)]:
    m = (WP['ctx']>=41)&(WP['ctx']<=56)&mfun(WP)
    if m.sum()<80: print(lab, 'n small', m.sum()); continue
    cur = lam_curve(WP, m, lams2)
    print(f'{lab:22s} n={m.sum():5d}: CRPS%', [f'{100*(c/cur[0][1]-1):+.1f}' for _,c,_ in cur[1:]], '| MASE%', [f'{100*(s/cur[0][2]-1):+.1f}' for _,_,s in cur[1:]])
print('--- by full length only, all ctx>=33 windows:')
for a,b in [(40,47),(48,54),(55,59),(60,69),(70,99),(100,999)]:
    m = (WP['ctx']>=33)&(WP['flen']>=a)&(WP['flen']<=b)
    if m.sum()<80: print(a,b,'n small',m.sum()); continue
    cur = lam_curve(WP, m, [0,0.5,0.75,1.0,1.25])
    print(f'flen {a}-{b}: n={m.sum():5d} CRPS%', [f'{100*(c/cur[0][1]-1):+.1f}' for _,c,_ in cur[1:]], '| MASE%', [f'{100*(s/cur[0][2]-1):+.1f}' for _,_,s in cur[1:]])
# gate potential: lambda(L) schedule vs lambda=1, using ctx (assume perfect gate), reweighted to origin-0 length distribution (ctx>=13 windows from fwd_11 + fwd_14 windows)
def sched(Lc, L1=40, L2=85, floor=0.0):
    return np.clip(1 - (Lc-L1)/(L2-L1), floor, 1.0)
Wall = pool(W11, W14, np.ones(len(W14['ids']),bool)) if False else None
for nm_,(L1,L2) in {'40-85':(40,85),'40-70':(40,70),'45-100':(45,100)}.items():
    lam_w = sched(WP['ctx'], L1, L2)
    q = WP['qo'] + lam_w[:,None,None]*(WP['qe']-WP['qo']); q = np.where(WP['pos'][:,None,None], np.maximum(q,0), q)
    qlg = ql_win(q, WP['y']); qlo = ql_win(np.where(WP['pos'][:,None,None], np.maximum(WP['qe'],0), WP['qe']), WP['y'])
    mg = (np.abs(WP['y']-q[:,:,4]).mean(1)/WP['scl']); mo_ = (np.abs(WP['y']-WP['qe'][:,:,4]).mean(1)/WP['scl'])
    for a,b in [(33,48),(49,64),(65,999),(41,999)]:
        m = (WP['ctx']>=a)&(WP['ctx']<=b)
        print(f'sched {nm_} ctx {a}-{b} n={m.sum()}: CRPS {qlo[m].sum()/WP["absy"][m].sum():.4f} -> {qlg[m].sum()/WP["absy"][m].sum():.4f} ; MASE {mo_[m].mean():.3f} -> {mg[m].mean():.3f}')
    print()
```