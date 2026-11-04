I now have the pieces for offline decode design. Three internals passes (fwd_2, fwd_8, fwd_9) contain `mlp_19`, so I can compute `x_n` and the pre-norm MLP output scale `rms_o` for 12,288 windows, each with both flips. Before relying on them I'll verify the arithmetic identity `resid_20 = a + post_ff_ln(ff1·h)` on these stored activations (which I checked once before), then build the exact context features for the same windows.

```python
# Build decode dataset: x_n, rms_o (from stored mlp_19 and ORIGINAL ff1), exact features; verify resid_20 identity
import numpy as np, torch, time
t0=time.time()
W1o_ = load_original('stacked_xf.19.ff1.weight').float()
pre_o = load_original('stacked_xf.19.pre_ff_ln.scale').float(); s19_o = load_original('stacked_xf.19.post_ff_ln.scale').float()
def rmsn(x, eps=1e-6): return x/torch.sqrt((x*x).mean(-1, keepdim=True)+eps)
recs=[]; XN=[]; RMS=[]; R20=[]; AA=[]
maxerr=0
for k in [2,8,9]:
    d=P[k]; n=len(d['meta']['item_id'])
    for s in range(0,n,1024):
        sl=slice(s,min(n,s+1024))
        a=torch.tensor(np.asarray(d['resid_19'][sl])+np.asarray(d['attn_out_19'][sl]))
        xn=rmsn(a)*pre_o
        h=torch.tensor(np.asarray(d['mlp_19'][sl]))
        m=h@W1o_.T
        rms=torch.sqrt((m*m).mean(-1)+1e-6)
        r20=a+s19_o*m/rms[...,None]
        err=float((r20-torch.tensor(np.asarray(d['resid_20'][sl]))).abs().max()); maxerr=max(maxerr,err)
        XN.append(xn.numpy()); RMS.append(rms.numpy())
    for i in range(n):
        recs.append((k, d['meta']['item_id'][i], int(d['meta']['origin'][i]), int(d['meta']['context_length'][i])))
XN=np.concatenate(XN); RMS=np.concatenate(RMS)
D=pd.DataFrame(recs, columns=['pass','item','origin','L']); D['split']=D.item.map(split_of)
print(XN.shape, RMS.shape, 'max |resid_20 - recomputed|', maxerr, 'time', round(time.time()-t0,1))
print(D.groupby(['pass','split']).size().to_dict())
print('rms_o: mean/std/min/max', RMS.mean(), RMS.std(), RMS.min(), RMS.max(), ' flip0 vs flip1 corr', np.corrcoef(RMS[:,0],RMS[:,1])[0,1])
```