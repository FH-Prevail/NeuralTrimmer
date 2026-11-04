Six new passes collected. Now one block ingests passes 19–24 into the dataset, deduplicating by (item, origin) and dropping context < 13. It rebuilds the exact features and all global arrays, then reruns the level-1 decoder study on the enlarged EXPL set (item-grouped 5-fold OOF, ν grid, CONF R²) and saves the decoder solutions to disk.

```python
import numpy as np, pandas as pd, json, time, pickle, torch
t0=time.time()
# ---------- 1. ingest new passes
W_old=pd.read_pickle('/work/W_v4.pkl'); Xold=np.load('/work/X_v4.npy'); zz=np.load('/work/QY_v4.npz'); Qold=zz['Q']; Yold=zz['Y']
seen={(i,int(o)) for i,o in zip(W_old.item,W_old.origin)}
Xl=[Xold]; Ql=[Qold]; Yl=[Yold]; meta=[]
for k in (19,20,21,22,23,24):
    d=f'/work/fwd_{k}'; m=json.load(open(d+'/meta.json')); keep=[]
    for j,(i,o,Lc) in enumerate(zip(m['item_id'],m['origin'],m['context_length'])):
        key=(i,int(o))
        if key in seen or Lc<13: continue
        seen.add(key); keep.append(j)
    keep=np.array(keep,dtype=int)
    r=np.load(d+'/resid_19.npy',mmap_mode='r'); a=np.load(d+'/attn_out_19.npy',mmap_mode='r'); h=np.load(d+'/mlp_19.npy',mmap_mode='r')
    z_=r[keep].astype(np.float64)+a[keep].astype(np.float64)
    xn=(z_/np.sqrt((z_**2).mean(-1,keepdims=True)+1e-6)*sc).astype(np.float32)
    Xl.append(np.concatenate([xn,np.asarray(h[keep],dtype=np.float32)],-1)); Ql.append(np.load(d+'/forecast_q.npy')[keep].astype(np.float64)); Yl.append(np.load(d+'/y.npy')[keep].astype(np.float64))
    for j in keep: meta.append((m['item_id'][j],int(m['origin'][j]),int(m['context_length'][j]),k))
    print(k,'new windows kept',len(keep),round(time.time()-t0),'s')
W=pd.concat([W_old[['item','origin','L','src']],pd.DataFrame(meta,columns=['item','origin','L','src'])],ignore_index=True)
W['expl']=W.item.map(is_expl)
X=np.concatenate(Xl,0); Q=np.concatenate(Ql,0); Y=np.concatenate(Yl,0); del Xl,Xold
np.save('/work/X_v5.npy',X); W.to_pickle('/work/W_v5.pkl'); np.savez('/work/QY_v5.npz',Q=Q,Y=Y)
print('total windows',len(W),'EXPL',int(W.expl.sum()),'CONF',int((~W.expl).sum()),'unique items',W.item.nunique())
# ---------- 2. exact features for all windows
def olsslope(v):
    k=len(v); t=np.arange(k)-(k-1)/2; return (t*v).sum()/(t*t).sum()
def compute_features(W,Q):
    n=len(W); Fd={k:np.zeros(n) for k in names_odd+['vol','lnLc','mad','dn','hL','sd','mu','lastv','madraw']}
    for r,(i,o) in enumerate(zip(W.item,W.origin)):
        c=Hh[i][:len(Hh[i])-o]; L=len(c); mu=c.mean(); sd_=c.std(); u=(c-mu)/max(sd_,1e-12); d=np.diff(u)
        Fd['sd'][r]=sd_; Fd['mu'][r]=mu; Fd['lastv'][r]=c[-1]; Fd['madraw'][r]=np.abs(np.diff(c)).mean()
        Fd['dall6'][r]=6*(u[-1]-u[0])/(L-1)
        Fd['s5'][r]=6*olsslope(u[-5:]); Fd['s10'][r]=6*olsslope(u[-10:]); Fd['s32'][r]=6*olsslope(u[-32:])
        Fd['curv6'][r]=6*(olsslope(u[-6:])-olsslope(u[-12:-6]))
        Fd['d1'][r]=d[-1]; Fd['d2'][r]=d[-2]; Fd['d3'][r]=d[-3]; Fd['last5'][r]=6*d[-5:].mean()
        Fd['lev'][r]=u[-1]; rng_=u.max()-u.min(); Fd['mnmx'][r]=2*(u[-1]-u.min())/rng_-1 if rng_>0 else 0
        Fd['fu'][r]=2*(d>0).mean()-1
        for nm,h in (('O6',5),('O3',2),('O1',0)): Fd[nm][r]=(Q[r,h,4]-c[-1])/max(sd_,1e-12)
        Fd['vol'][r]=d.std(); Fd['lnLc'][r]=np.log(L/25); Fd['mad'][r]=np.abs(d).mean()
        Fd['dn'][r]=abs(u[-1]-u[0])/(L-1)/max(Fd['mad'][r],1e-9); Fd['hL'][r]=max(0,np.log(L/40))
    Fd=pd.DataFrame(Fd)
    for base in ('dall6','O6','s10'):
        for e in ('vol','lnLc','mad','hL','dn'): Fd[base+'*'+e]=Fd[base]*Fd[e]
    return Fd
F=compute_features(W,Q)
sd=F.sd.values; madraw=F.madraw.values; absy=np.abs(Y).sum(1)
valid=(~F.isna().any(axis=1).values)&(madraw>0)&(sd>0)
res_=(Y-Q[:,:,4])/sd[:,None]; sstar=(res_*pi[None,:]).sum(1)/(pi**2).sum()
binid=np.digitize(W.L.values,bins)-1; wlen_all=wts(np.arange(len(W)))
expl_all=np.where(valid&W.expl.values)[0]; conf=np.where(valid&~W.expl.values)[0]
sw_sd=np.clip(sd/np.median(sd[expl_all]),0.2,5.0)
b0=score(np.zeros(len(conf)),conf); print('ORIGINAL on CONF (new)',{k:round(v,4) for k,v in b0.items()},'n_conf',len(conf),'n_expl',len(expl_all))
item_codes=pd.factorize(W.item)[0]; fold=np.random.RandomState(0).randint(0,5,item_codes.max()+1)[item_codes]
Xm=np.load('/work/X_v5.npy',mmap_mode='r'); mu_col=np.asarray(Xm[expl_all[:4000]]).mean((0,1)).astype(np.float32)
cols30=old24+new6; cols=cols30; Tall=np.nan_to_num(F[cols30].values.astype(np.float64))
nus=[3e-3,1e-2,3e-2]
res_all=study(expl_all,'ALL-EXPL v5')
pickle.dump({'beta':res_all[2]},open('/work/dec_v5_full.pkl','wb'))
```