Now I'll merge the new long-context internals with the earlier ones: EXPL windows only, split by item for validation. For each window I need the normalized forecast levels Z_h, the last-value feature, the exact layer-19 MLP input, and the slope features. Then I'll refit the mixed-slope decode and check held-out R² separately for single-patch and multi-patch contexts. That tests whether the extra long-context data fixes the weak L > 32 read-out.

```python
import numpy as np, json, pandas as pd
def build_ds(k, r19, a19_, r20, fq_path, meta_path):
    m = json.load(open(meta_path)); ids = np.array(m['item_id']); org = np.array(m['origin'])
    cx = [hist[i][:len(hist[i])-o] for i,o in zip(ids,org)]
    mu_ = np.array([c.mean() for c in cx]); sd_ = np.array([c.std() for c in cx]); sdi = np.where(sd_>0, sd_, np.inf)
    last_ = np.array([c[-1] for c in cx])
    fq_ = np.load(fq_path).astype(np.float64)
    a = (r19.astype(np.float64)+a19_.astype(np.float64))
    x = a/np.sqrt((a**2).mean(-1,keepdims=True)+1e-6)*spre
    sc_ = np.array([np.mean(np.abs(np.diff(c))) for c in cx])
    return dict(ids=ids, org=org, L=np.array([len(c) for c in cx]), mu=mu_, sd=sd_, last=last_, ctx=cx,
        osl=np.array([ols_slope(c) for c in cx])/sdi, d3=np.array([sl(c,3) for c in cx])/sdi, d1=np.array([sl(c,1) for c in cx])/sdi,
        dall=np.array([(c[-1]-c[0])/(len(c)-1) for c in cx])/sdi,
        Z=(fq_[:,:,4]-mu_[:,None])/sdi[:,None], lastn=(last_-mu_)/sdi, x19=x, r20=r20.astype(np.float64), scale=sc_,
        conf=np.array([split_of(i) for i in ids]), ok=(sd_>1e-9)&(sc_>0))
ds2 = build_ds(2, Lr[19], At[19], Lr[20], '/work/fwd_2/forecast_q.npy', '/work/fwd_2/meta.json')
r19_7 = np.load('/work/fwd_7/resid_19.npy'); a19_7 = np.load('/work/fwd_7/attn_out_19.npy'); r20_7 = np.load('/work/fwd_7/resid_20.npy')
ds7 = build_ds(7, r19_7, a19_7, r20_7, '/work/fwd_7/forecast_q.npy', '/work/fwd_7/meta.json')
print('ds7: n', len(ds7['ids']), ' L quantiles', np.quantile(ds7['L'],[0,.25,.5,.75,1]), ' EXPL ok', (~ds7['conf'] & ds7['ok']).sum(), ' dup windows with fwd_2:', len(set(zip(ds2['ids'],ds2['org']))&set(zip(ds7['ids'],ds7['org']))))
# check x19 reconstruction for ds7 equals the real MLP input: resid_20 - x? (cannot without mlp); skip. Merge EXPL
def merge(dsa, dsb):
    out={}
    for k in ['ids','org','L','mu','sd','last','osl','d3','d1','dall','Z','lastn','x19','r20','scale','conf','ok']:
        out[k]=np.concatenate([dsa[k],dsb[k]],0)
    out['ctx']=dsa['ctx']+dsb['ctx']; return out
DS = merge(ds2, ds7)
selE = (~DS['conf']) & DS['ok']
idxE = np.where(selE)[0]
print('merged EXPL windows:', len(idxE), ' of which L>32:', (DS['L'][idxE]>32).sum())
# item-based split
rngm = np.random.RandomState(11); uit = np.unique(DS['ids'][idxE]); hset = set(rngm.choice(uit, len(uit)//2, replace=False))
trI = np.array([i for i in idxE if DS['ids'][i] in hset]); vaI = np.array([i for i in idxE if DS['ids'][i] not in hset])
def heldout2(target, lam, rest=None):
    a = trI if rest is None else trI[rest(trI)]; b = vaI if rest is None else vaI[rest(vaI)]
    Xt,yt = stack_odd(DS['x19'], target, a); Xv,yv = stack_odd(DS['x19'], target, b)
    bb,xm,ym = ridge_fit(Xt,yt,lam); return round(r2(yt,(Xt-xm)@bb+ym),3), round(r2(yv,(Xv-xm)@bb+ym),3)
zmix = DS['osl']+0.4*DS['d3']
for lam in (0.1,0.3,1.0,3.0):
    print('lam',lam,' all', heldout2(zmix,lam), ' L<=32', heldout2(zmix,lam,lambda ix: DS['L'][ix]<=32), ' L>32', heldout2(zmix,lam,lambda ix: DS['L'][ix]>32))
```