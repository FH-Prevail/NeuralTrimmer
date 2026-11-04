That failed because the fwd_25 windows include contexts shorter than 13, which have no length bin; the sim and the origin-0 reweighting only cover L ≥ 13. I'll restrict the length-reweighted metrics to L ≥ 13 and report raw numbers for both the full CONF set and the L ≥ 13 subset.

```python
import numpy as np
def lenw(idx):
    b=np.digitize(L25[idx],bins)-1; assert b.min()>=0
    pdat=np.bincount(b,minlength=7)/len(idx); return (p_eval/np.maximum(pdat,1e-9))[b]
for nm,m in (('CONF items, all L',isC),('CONF items, L>=13',isC&(L25>=13)),('EXPL items, L>=13',isE&(L25>=13))):
    idx=np.where(m)[0]; w=lenw(idx) if nm.endswith('13') else None; print(nm,'n=%d'%len(idx))
    base=metrics(q_o,idx); basew=metrics(q_o,idx,w)
    for lab,q in (('v3b-1',q_3),('v4a',q_4)):
        c,ms=metrics(q,idx); cw,msw=metrics(q,idx,w)
        print('   %-6s CRPS %.5f (%6.2f%%) MASE %.3f (%6.2f%%) | origin0-mix CRPS %6.2f%% MASE %6.2f%%'%(lab,c,100*(c/base[0]-1),ms,100*(ms/base[1]-1),100*(cw/basew[0]-1),100*(msw/basew[1]-1)))
idx=np.where(isC)[0]
def perwin(q,idx):
    d=Y25[idx][:,:,None]-q[idx]; return (2*np.abs(d*((d<=0)-qs))).mean(2).sum(1)
dl=perwin(q_4,idx)-perwin(q_3,idx); ay=np.abs(Y25[idx]).sum(1).sum()
print('CONF all: v4a - v3b-1 CRPS diff %.5f se %.5f (rel %.2f%%)'%(dl.sum()/ay, dl.std()*np.sqrt(len(dl))/ay, 100*dl.sum()/perwin(q_3,idx).sum()))
key={(i,int(o)):k for k,(i,o) in enumerate(zip(ids,org))}
rows=[(r,key[(i,int(o))]) for r,(i,o) in enumerate(zip(W.item,W.origin)) if (i,int(o)) in key]
ra=np.array([a for a,b in rows]); rb=np.array([b for a,b in rows])
sh4=(q_4[rb,5,4]-q_o[rb,5,4])/sd11[rb]; sh3=(q_3[rb,5,4]-q_o[rb,5,4])/sd11[rb]
sl,ic,rv,_,_=stats.linregress(0.95*s_new[ra],sh4); print('v4a realized 6-step shift vs 0.95*s_new (n=%d): slope %.3f intercept %.3f corr %.3f'%(len(ra),sl,ic,rv))
cm=isC[rb]; sl2,ic2,rv2,_,_=stats.linregress(0.95*s_new[ra][cm],sh4[cm]); print('  CONF only: slope %.3f intercept %.3f corr %.3f'%(sl2,ic2,rv2))
print('std realized 6-step shifts: v4a %.3f v3b-1 %.3f ; corr(v4a,v3b-1) %.3f'%(sh4.std(),sh3.std(),np.corrcoef(sh4,sh3)[0,1]))
idx=np.where(isC&(L25>=13))[0]; w=lenw(idx); base=metrics(q_o,idx); basew=metrics(q_o,idx,w)
print('dose-response of v4a on CONF L>=13 (% vs orig): overall CRPS MASE | origin-0 mix CRPS MASE')
for lam in (0.7,0.8,0.9,1.0,1.1,1.2,1.3):
    q=q_o+lam*(q_4-q_o); c,ms=metrics(q,idx); cw,msw=metrics(q,idx,w)
    print('  lam %.1f: %6.2f %6.2f | %6.2f %6.2f'%(lam,100*(c/base[0]-1),100*(ms/base[1]-1),100*(cw/basew[0]-1),100*(msw/basew[1]-1)))
```