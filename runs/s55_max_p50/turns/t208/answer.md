The `x_n = RMSNorm(resid_19 + attn_out_19) · scale` formula reproduces the saved MLP hidden activations to 7e-6, so I can build the decoder inputs `[x_n, h]` from any pass that has them. I'll now assemble the dataset from every usable internals pass (fwd_2, 8, 9, 12, 17, 18). For each window I dedupe by item and origin, tag it EXPL or CONF, keep context ≥ 13, and store `[x_n, h]` for both flips together with the original forecasts and targets. I'll save the arrays to disk so a restart can't lose them.

```python
import numpy as np, json, hashlib, os, time, pandas as pd
t0=time.time()
def is_expl(i): return int(hashlib.md5(str(i).encode()).hexdigest(),16)%1000 < 500
sc=load('stacked_xf.19.pre_ff_ln.scale').double().numpy()
Hh = {i: np.asarray(h,dtype=np.float64) for i,h in zip(PRACTICE.item_id, PRACTICE.history)}
seen=set(); Xl=[]; Ql=[]; Yl=[]; meta=[]
for k in (8,9,2,17,18,12):
    d=f'/work/fwd_{k}'; m=json.load(open(d+'/meta.json'))
    keep=[]
    for j,(i,o,Lc) in enumerate(zip(m['item_id'],m['origin'],m['context_length'])):
        key=(i,int(o))
        if key in seen or Lc<13: continue
        seen.add(key); keep.append(j)
    keep=np.array(keep,dtype=int)
    r=np.load(d+'/resid_19.npy',mmap_mode='r'); a=np.load(d+'/attn_out_19.npy',mmap_mode='r'); h=np.load(d+'/mlp_19.npy',mmap_mode='r')
    z=r[keep].astype(np.float64)+a[keep].astype(np.float64)
    xn=(z/np.sqrt((z**2).mean(-1,keepdims=True)+1e-6)*sc).astype(np.float32)
    Xl.append(np.concatenate([xn,np.asarray(h[keep],dtype=np.float32)],-1))
    Ql.append(np.load(d+'/forecast_q.npy')[keep]); Yl.append(np.load(d+'/y.npy')[keep])
    for j in keep: meta.append((m['item_id'][j],int(m['origin'][j]),int(m['context_length'][j]),k))
    print(k,'kept',len(keep),'cum',len(seen), round(time.time()-t0,1),'s')
X=np.concatenate(Xl,0); Q=np.concatenate(Ql,0).astype(np.float64); Y=np.concatenate(Yl,0).astype(np.float64)
W=pd.DataFrame(meta,columns=['item','origin','L','src']); W['expl']=W.item.map(is_expl)
print(X.shape,Q.shape,Y.shape,'EXPL',W.expl.sum(),'CONF',(~W.expl).sum())
print('by src & split:\n',W.groupby(['src','expl']).size().unstack())
np.save('/work/X_v4.npy',X); W.to_pickle('/work/W_v4.pkl'); np.savez('/work/QY_v4.npz',Q=Q,Y=Y)
# sanity: forecast units (raw) -> compare median at h=6 with last ctx value
last=np.array([Hh[i][len(Hh[i])-o-1] for i,o in zip(W.item,W.origin)])
print('median fc6/last ratio pct (5,50,95):',np.percentile(Q[:,5,4]/last,[5,50,95]).round(3), ' y6/last:',np.percentile(Y[:,5]/last,[5,50,95]).round(3))
```