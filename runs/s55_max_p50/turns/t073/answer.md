The σ-unit least-squares fit was the wrong tool: it over-weights tiny-σ windows and gives coefficients that worsen the loss, even though `h·d3` (recent slope) alone helped the holdout (0.1244 → 0.1228). Everything else I do offline has to be aligned with the metric, so I'll use a direct grid over raw-unit coefficients scored by CRPS and MASE, choosing on one half of the EXPL items and testing on the other. The question is whether combining the whole-window slope with the recent 3-year slope beats the slope alone (the data show acceleration), starting from the original model's forecasts, since that is what the injection modifies.

```python
import numpy as np, itertools
d3_raw = np.array([sl(c,3) for c in ctx6]); d1_raw = np.array([sl(c,1) for c in ctx6]); dall6 = W6.dall.values
mask_ok = ok6
ids6 = W6.item_id.values
ui6 = np.unique(ids6[mask_ok]); rr = np.random.RandomState(7); hA = set(rr.choice(ui6, len(ui6)//2, replace=False))
inA6 = np.array([i in hA for i in ids6]) & mask_ok
inB6 = (~np.array([i in hA for i in ids6])) & mask_ok
def post(Qbase, ca, cb, cc, mask, feats):
    adj = (ca*feats[0] + cb*feats[1] + cc*feats[2])
    return score(Y6, Qbase + (np.arange(1,7)[None,:,None])*adj[:,None,None], sc6, mask)
for nm,Qb in (('ORIGINAL base',Qo6),('EDITED v2 base',Qe6)):
    print('=====', nm, ' half A base', np.round(score(Y6,Qb,sc6,inA6),4), ' half B base', np.round(score(Y6,Qb,sc6,inB6),4))
    res=[]
    for ca in (0,0.25,0.5,0.75,1.0):
        for cb in (0,0.15,0.3,0.45,0.6):
            a = post(Qb,ca,cb,0,inA6,(osl6,d3_raw,dall6)); res.append((a[0],ca,cb,a[1]))
    res.sort(); print('top-4 on half A by CRPS (CRPS, c_osl, c_d3, MASE):', [tuple(np.round(r,4)) for r in res[:4]])
    bestA = res[0]; bB = post(Qb,bestA[1],bestA[2],0,inB6,(osl6,d3_raw,dall6))
    print('   -> half B at A-best:', np.round(bB,4))
    # osl only / d3 only best on A
    for lab,(ia,ib) in (('osl only',(0,None)),('d3 only',(None,0))):
        r2_=[]
        for c in (0.25,0.5,0.75,1.0,1.25):
            ca_,cb_ = (c,0) if ia==0 else (0,c); a = post(Qb,ca_,cb_,0,inA6,(osl6,d3_raw,dall6)); r2_.append((a[0],c))
        r2_.sort(); c=r2_[0][1]; ca_,cb_ = (c,0) if ia==0 else (0,c)
        print('  ',lab,'best c on A:',c,' half B:', np.round(post(Qb,ca_,cb_,0,inB6,(osl6,d3_raw,dall6)),4))
```