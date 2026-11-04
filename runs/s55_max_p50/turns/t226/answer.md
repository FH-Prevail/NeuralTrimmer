In the exact-feature setting, richer gating adds only 0.35–0.5 pt in crps0 (but about 1 pt in mase0), while the decoded version of the same 30 features is 0.9 pt behind exact. The decode noise matters more than the feature set. Two quick tests aimed at it:

1. Does dropping the noisy "own forecast" (O) features, which have the worst decode R², hurt or help once decode noise is included?
2. Distillation: decode the exact-feature oracle shift directly as a single target (a single ridge, trained on a noise-free label) instead of combining 30 separately decoded features. This costs one study run with extra target columns.

```python
import numpy as np
# --- 1. subset tests on decoded features (nu=.003)
def l2_subset(res,nu,keep,lam2=1e-2):
    ix=[cols30.index(k) for k in keep]
    oof=res[0][nu][:,ix]; cf=res[1][nu][:,ix]; scl=oof.std(0)+1e-9
    lo_,hi_=np.percentile(sstar[expl_all],(5,95)); t=np.clip(sstar[expl_all],lo_,hi_); w=sw_sd[expl_all]
    c=l2_fit(oof,t,w,lam2,scl); return (cf/scl)@c
allO=[c for c in cols30 if c.startswith('O')]
subsets={'all30':cols30,'no O at all':[c for c in cols30 if c not in allO],
         'O6 family only (drop O3,O1)':[c for c in cols30 if c not in ('O3','O1')],
         'no products':[c for c in cols30 if '*' not in c]}
for k,v in subsets.items(): show('%-30s (%d)'%(k,len(v)), l2_subset(res_all,3e-3,v))
# --- 2. distillation of exact-feature oracle shifts
def exact_oracle(cs,lam2=1e-2):
    A=np.nan_to_num(G[cs].values); s_=A[expl_all].std(0)+1e-9
    c=l2_fit(A[expl_all],tgt[expl_all],sw_sd[expl_all],lam2,s_); return (A/s_)@c
Tor={'Torc30':exact_oracle(cols30),'TorcE1':exact_oracle(E1),'TorcE2':exact_oracle(E2,3e-2)}
for k,v in Tor.items(): print(k,'std %.3f  corr with sstar(clipped) on CONF %.3f'%(v.std(),np.corrcoef(v[conf],np.clip(sstar[conf],-4,4))[0,1]))
Tall_bak,cols_bak=Tall.copy(),list(cols30)
Tall=np.concatenate([Tall_bak]+[v[:,None] for v in Tor.values()],1); cols30=cols_bak+list(Tor.keys())
res_ext=study(expl_all,'ALL-EXPL + oracle targets')
oc=lambda nm: cols30.index(nm)
for nu in (3e-3,1e-2,3e-2):
    for nm in Tor:
        j=oc(nm); sc_=res_ext[1][nu][:,j]; so=res_ext[0][nu][:,j]
        k=(so*np.clip(sstar[expl_all],-4,4)).sum()/(so*so).sum()
        show('distill %s nu=%g (calib k=%.2f applied)'%(nm,nu,k),k*sc_); 
        if nm=='TorcE2': show('distill %s nu=%g (k=1)'%(nm,nu),sc_)
Tall=Tall_bak; cols30=cols_bak
```