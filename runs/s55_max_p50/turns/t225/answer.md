With the larger dataset the new pipeline beats v3b-1 in the sim on the enlarged CONF set (12,958 windows). The gains hold across lengths and origins:

| Metric | New pipeline | v3b-1 |
|---|---|---|
| crps0 | −14.5% | −12.5% |
| mase0 | −16.3% | −13.7% |
| raw CRPS | −11.6% | −9.1% |
| raw MASE | −12.7% | −8.5% |

It is about 2 pts better at each of origins 6–9, better in every length bin, and the >60 bins are no longer as harmful (+8.5% vs +16–20% in v3b-1).

Before building weights, I'll check whether richer gating features are worth decoding. I add the following feature families:
- gates (vol, lnL, regularity dn) on the other odd bases (level, position in range, slopes, last diff, curvature);
- second-order gates on the main bases.

I test them first with exact features (instant). If the exact version gains more than about 1 pt, I'll test the decoded version.

```python
import numpy as np, pandas as pd
def build_ext(F):
    G=F.copy(); odd_b=['mnmx','lev','d1','s5','s32','curv6','fu']
    for b in odd_b:
        for e in ('vol','lnLc','dn'): G[b+'*'+e]=G[b]*G[e]
    ev={'vol2':G.vol**2,'lnL2':G.lnLc**2,'dn2':G.dn**2,'vol.dn':G.vol*G.dn,'vol.lnL':G.vol*G.lnLc,'dn.lnL':G.dn*G.lnLc}
    for b in ('dall6','O6','s10'):
        for k,v in ev.items(): G[b+'*'+k]=G[b]*v
    return G
G=build_ext(F); G=G.replace([np.inf,-np.inf],np.nan)
E1=cols30+[f'{b}*{e}' for b in ['mnmx','lev','d1','s5','s32','curv6','fu'] for e in ('vol','lnLc','dn')]
E2=E1+[f'{b}*{k}' for b in ('dall6','O6','s10') for k in ('vol2','lnL2','dn2','vol.dn','vol.lnL','dn.lnL')]
lo_,hi_=np.percentile(sstar[expl_all],(5,95)); tgt=np.clip(sstar,lo_,hi_)
def exact_eval(cs,lam2=1e-2,w=None):
    A=np.nan_to_num(G[cs].values); s_=A[expl_all].std(0)+1e-9
    c=l2_fit(A[expl_all],tgt[expl_all],sw_sd[expl_all],lam2,s_); sh=(A[conf]/s_)@c
    return rel(score(sh,conf),b0)
for lab,cs in (('cols30',cols30),('E1 (+21)',E1),('E2 (+39)',E2)):
    for lam2 in (1e-2,1e-1):
        r=exact_eval(cs,lam2); print('EXACT %-9s nfeat=%2d lam2=%-5g CONF crps0 %6.2f mase0 %6.2f | raw crps %6.2f mase %6.2f'%(lab,len(cs),lam2,r['crps0'],r['mase0'],r['crps'],r['mase']))
# for reference: how far is the decoded 30-feature fit from the exact 30-feature fit now?
print('decoded cols30 (nu=.003,lam2=.01): crps0 -14.44 mase0 -16.19')
```