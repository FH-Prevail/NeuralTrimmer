Pass 8 is done. I'll write a loader that turns a saved internals pass into the objects I need: window features, the model's own 6-step response, the MLP-19 input x_n, and the natural MLP output RMS for each flip. I'll load pass 8, sanity-check it against the earlier numbers, and see how the decode quality changes with the extra EXPL windows.

```python
import numpy as np, pandas as pd, json
ff1_o_t=load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float64)
def load_pass(k, with_h=True):
    d=f'/work/fwd_{k}'; meta=json.load(open(f'{d}/meta.json'))
    ids=np.array(meta['item_id']).astype(str); org=np.array(meta['origin']).astype(int)
    R=np.load(f'{d}/resid_19.npy').astype(np.float64); A=np.load(f'{d}/attn_out_19.npy').astype(np.float64)
    a=R+A; xn=a/np.sqrt((a**2).mean(-1,keepdims=True)+1e-6)*sc_ff
    q=np.load(f'{d}/forecast_q.npy'); y=np.load(f'{d}/y.npy')
    ctx=[hist[i][:len(hist[i])-kk] for i,kk in zip(ids,org)]
    Fk=pd.DataFrame([feats(c) for c in ctx]); Fk['id']=ids; Fk['origin']=org; Fk['split']=[split_map[i] for i in ids]
    last=np.array([c[-1] for c in ctx]); O6k=(q[:,5,4]-last)/Fk.sig.values
    out=dict(F=Fk,xn=xn,q=q,y=y,O6=O6k,last=last,a=a)
    if with_h and os.path.exists(f'{d}/mlp_19.npy'):
        h=np.load(f'{d}/mlp_19.npy').astype(np.float64); o=np.einsum('npj,ij->npi',h,ff1_o_t)
        out['h']=h; out['o']=o; out['rms_o']=np.sqrt((o**2).mean(-1)+1e-6)
        out['r20']=np.load(f'{d}/resid_20.npy').astype(np.float64)
    return out
P8=load_pass(8)
print('pass8 windows',len(P8['F']),'EXPL share',(P8['F'].split=='EXPL').mean(),'L median',P8['F'].L.median(),'origins',np.bincount(P8['F'].origin)[6:])
print('rms_o: mean %.3f cv %.2f'%(P8['rms_o'].mean(),P8['rms_o'].std()/P8['rms_o'].mean()))
# check post-norm arithmetic: resid_20 - a == s19*o/rms(o)  (captured activations, one RMSNorm)
chk=P8['a']+s19*P8['o']/P8['rms_o'][...,None]-P8['r20']; print('max|resid20 - (a + post_ff_ln(o))| = %.2e (resid scale %.2f)'%(np.abs(chk).max(),np.abs(P8['r20']).mean()))
# decode R2: train on pass 8 EXPL, test on earlier CONF windows (XN, tgt from fwd_2+fwd_7)
F8=P8['F']; n8=len(F8)
t8={'dall6':6*F8.dall.values,'O6':P8['O6'],'needed(1.4)':1.4*6*F8.dall.values-P8['O6']}
for tname,t in t8.items():
    print(tname,'train pass8 (n=%d) -> R2 on old CONF windows: %.3f'%(n8,max(fit_eval(P8['xn'],t,XN[isC],tgt[tname][isC],al) for al in [10,30,100])))
```