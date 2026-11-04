The paired result on all 18,000 windows (EXPL and CONF mixed): CRPS −17.36% (se 0.0007), MASE −18.7% for v4a, against −16.99% and −17.9% for v3b-1. That is better, but far less than the sim's +2.6 pts. The 18,000 windows include EXPL items that were in-sample for both decoders, so the honest comparison is on the CONF items only. I'll compare v4a and v3b-1 on the same CONF windows (also reweighted to the origin-0 length mix), check how well the realized shift follows the decoded shift, and run a dose-response on the realized shifts to find the best multiplier.

```python
import numpy as np, pandas as pd
f25=np.load('/work/fwd_25/forecast_edited.npz'); 
ids=f25['item_id']; org=f25['origin']; L25=f25['context_length']; Y25=f25['y'].astype(float)
assert (ids==fe['item_id']).all() and (org==fe['origin']).all()
q_o=fo['q'].astype(float); q_3=fe['q'].astype(float); q_4=f25['q'].astype(float)
isE=np.array([is_expl(i) for i in ids]); isC=~isE
mad25=np.array([np.abs(np.diff(Hh[i][:len(Hh[i])-o])).mean() for i,o in zip(ids,org)])
def metrics(q,idx,w=None):
    d=Y25[idx][:,:,None]-q[idx]; ql=(2*np.abs(d*((d<=0)-qs))).mean(2).sum(1); ms=(np.abs(Y25[idx]-q[idx][:,:,4])/mad25[idx][:,None]).mean(1)
    ay=np.abs(Y25[idx]).sum(1); w=np.ones(len(idx)) if w is None else w
    return (w*ql).sum()/(w*ay).sum(), (w*ms).sum()/w.sum()
def lenw(idx):
    b=np.digitize(L25[idx],bins)-1; pdat=np.bincount(b,minlength=7)/len(idx); return (p_eval/np.maximum(pdat,1e-9))[b]
for nm,m in (('CONF items',isC),('EXPL items',isE)):
    idx=np.where(m)[0]; w=lenw(idx); print(nm,'n=%d'%len(idx))
    base=metrics(q_o,idx); basew=metrics(q_o,idx,w)
    for lab,q in (('v3b-1',q_3),('v4a',q_4)):
        c,ms=metrics(q,idx); cw,msw=metrics(q,idx,w)
        print('   %-6s CRPS %.5f (%.2f%%) MASE %.3f (%.2f%%) | origin0-mix CRPS %.2f%% MASE %.2f%%'%(lab,c,100*(c/base[0]-1),ms,100*(ms/base[1]-1),100*(cw/basew[0]-1),100*(msw/basew[1]-1)))
# paired v4a - v3b-1 on CONF with se
idx=np.where(isC)[0]
def perwin(q):
    d=Y25[idx][:,:,None]-q[idx]; return (2*np.abs(d*((d<=0)-qs))).mean(2).sum(1)
dl=perwin(q_4)-perwin(q_3); ay=np.abs(Y25[idx]).sum(1).sum()
print('CONF: v4a - v3b-1 CRPS diff %.5f  se %.5f  (rel to v3b-1 CRPS %.2f%%)'%(dl.sum()/ay, dl.std()*np.sqrt(len(dl))/ay, 100*dl.sum()/perwin(q_3).sum()))
# realized shift vs decoded s_new on overlapping windows (from dataset W), CONF only
key={(i,int(o)):k for k,(i,o) in enumerate(zip(ids,org))}
rows=[(r,key[(i,int(o))]) for r,(i,o) in enumerate(zip(W.item,W.origin)) if (i,int(o)) in key]
ra=np.array([a for a,b in rows]); rb=np.array([b for a,b in rows])
sh4=(q_4[rb,5,4]-q_o[rb,5,4])/sd11[rb]; sh3=(q_3[rb,5,4]-q_o[rb,5,4])/sd11[rb]
sl,ic,rv,_,_=stats.linregress(0.95*s_new[ra],sh4); print('v4a realized 6-step shift vs 0.95*s_new (n=%d): slope %.3f intercept %.3f corr %.3f'%(len(ra),sl,ic,rv))
print('std of realized shifts: v4a %.3f  v3b-1 %.3f ; corr(v4a,v3b-1) %.3f'%(sh4.std(),sh3.std(),np.corrcoef(sh4,sh3)[0,1]))
# dose-response on realized shifts (CONF items): q(lam)=q_o+lam*(q_4-q_o)
print('dose-response of v4a on CONF (CRPS%% vs orig, MASE%% vs orig) overall | origin-0 mix:')
base=metrics(q_o,idx); basew=metrics(q_o,idx,lenw(idx))
for lam in (0.7,0.8,0.9,1.0,1.1,1.2,1.3):
    q=q_o+lam*(q_4-q_o); c,ms=metrics(q,idx); cw,msw=metrics(q,idx,lenw(idx))
    print('  lam %.1f: CRPS %6.2f MASE %6.2f | mix CRPS %6.2f MASE %6.2f'%(lam,100*(c/base[0]-1),100*(ms/base[1]-1),100*(cw/basew[0]-1),100*(msw/basew[1]-1)))
```