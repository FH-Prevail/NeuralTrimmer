This is an important finding about my own edit. On long-context windows v3b-1 stops helping and then hurts: CRPS -0.8% and MASE -5.8% at context 41-80, but CRPS +11.8% and MASE +24.5% at context over 80, both significant (se 0.16 and 0.14). The gain declines monotonically with context length: about -18% at 13-32, -10% at 33-48, -1% at 49-80, and harm beyond.

My hypothesis is that decode noise does the damage. The target shift shrinks roughly as 1/L, because the 6-step drift in std units gets smaller on long series, but the decoder's absolute noise does not shrink, so on long windows the shift is mostly noise. I'll test this on the paired forecasts at no cost. I'll compute the realized median shift of the edited model against the exact designed target per context bin, and a free dose-response: CRPS and MASE of orig + λ·(edited - orig) for λ from 0 to 1.2 per context bin, pooling fwd_14 with the longer windows of fwd_11.

```python
def lf2(k, which):
    z = np.load(f'/work/fwd_{k}/forecast_{which}.npz', allow_pickle=True); return {a: z[a] for a in z.files}
o14, e14 = lf2(14,'original'), lf2(14,'edited')
def prep(o, e):
    ids_, org_, ctx_ = o['item_id'], o['origin'], o['context_length']; y_ = o['y']; n_=len(ids_)
    last_=np.zeros(n_); sig_=np.zeros(n_); scl_=np.zeros(n_); dall_=np.zeros(n_); pos_=np.zeros(n_,bool)
    for i,(s,k) in enumerate(zip(ids_, org_)):
        hs = np.asarray(hist[str(s)], float); L = len(hs)-k; c = hs[:L]
        sd = c.std() or 1.0; last_[i]=c[-1]; sig_[i]=sd; scl_[i]=np.abs(np.diff(c)).mean(); dall_[i]=((c[-1]-c[0])/sd)/(L-1); pos_[i]=np.all(hs>=0)
    return dict(ids=ids_, org=org_, ctx=ctx_, y=y_, last=last_, sig=sig_, scl=scl_, dall=dall_, pos=pos_,
                qo=o['q'].astype(float), qe=e['q'].astype(float), absy=o['abs_y'])
W14 = prep(o14, e14)
W11 = prep(D['orig'], {'q': D['v3b1']['q']}) if False else None
W11 = dict(ids=ids, org=org, ctx=ctx, y=y, last=last, sig=sig, scl=scl, dall=Fe[:,0], pos=pos, qo=qo, qe=qb, absy=D['orig']['abs_y'])
def lam_curve(W, m, lams):
    out=[]
    for lam in lams:
        q = W['qo'] + lam*(W['qe']-W['qo'])
        q = np.where(W['pos'][:,None,None], np.maximum(q,0), q)
        ql = ql_win(q, W['y'])
        cr = ql[m].sum()/W['absy'][m].sum(); ms = (np.abs(W['y']-q[:,:,4]).mean(1)/W['scl'])[m].mean()
        out.append((lam, cr, ms))
    return out
lams = [0,0.25,0.5,0.75,1.0,1.25]
# pooled: fwd_14 (all windows) + fwd_11 windows with ctx>=33
def pool(W1, W2, m2):
    return {k:(np.concatenate([W1[k], W2[k][m2]]) if isinstance(W1[k], np.ndarray) else None) for k in W1}
m11 = ctx>=33
WP = pool(W14, W11, m11)
bins2 = [(33,40),(41,48),(49,56),(57,64),(65,80),(81,999)]
print('dose-response of lambda (orig + lam*(edited-orig)) by ctx bin: CRPS (rel to lam=0) / MASE; n')
for a,b in bins2:
    m = (WP['ctx']>=a)&(WP['ctx']<=b)
    cur = lam_curve(WP, m, lams)
    print(f'ctx {a}-{b} n={m.sum():5d}: CRPS%', [f'{100*(c/cur[0][1]-1):+.1f}' for _,c,_ in cur], '| MASE%', [f'{100*(s/cur[0][2]-1):+.1f}' for _,_,s in cur])
# noise-vs-signal: realized median shift at h=6 vs exact designed T (v3a-style) by ctx bin on fwd_14 + fwd_11(ctx>=33)
def own6(W): return (W['qo'][:,5,4]-W['last'])/W['sig']
real6 = (WP['qe'][:,5,4]-WP['qo'][:,5,4])/WP['sig']
Tdes = 0.65*(1.8*6*WP['dall'] - own6(WP))
print('ctx bin | std(realized h6 shift) | std(designed T) | corr | slope realized on designed | std(resid)')
for a,b in bins2:
    m = (WP['ctx']>=a)&(WP['ctx']<=b)
    r_, t_ = real6[m], Tdes[m]
    sl_ = (r_*t_).sum()/(t_**2).sum(); resid = r_-sl_*t_
    print(f'{a}-{b}: {r_.std():.3f} | {t_.std():.3f} | {np.corrcoef(r_,t_)[0,1]:.3f} | {sl_:.2f} | {resid.std():.3f}')
```