Dataset assembled: 17,822 windows (11,948 EXPL, 5,874 CONF), each with `[x_n, h]` for both flips, the original forecasts and the targets. Now the label-free "exact" features of each window (whole-context drift, OLS slopes, last differences, level, position in range, the original model's own 6/3/1-step change, volatility, length terms and their products). The same pass:

- measures the realized shift profile of v3b-1 from fwd_11 and calibrates the old decoder vectors against it;
- validates my MASE definition against the saved `mase`;
- sets up the sim for translating the fan.

```python
import numpy as np, pandas as pd, json, time
from scipy import stats
t0=time.time()
W=pd.read_pickle('/work/W_v4.pkl'); z=np.load('/work/QY_v4.npz'); Q=z['Q']; Y=z['Y']
n=len(W)
def olsslope(v):
    k=len(v); t=np.arange(k)-(k-1)/2; return (t*v).sum()/(t*t).sum()
names_odd=['dall6','s5','s10','s32','curv6','d1','d2','d3','last5','lev','mnmx','fu','O6','O3','O1']
F={k:np.zeros(n) for k in names_odd+['vol','lnLc','mad','dn','hL','sd','mu','lastv','madraw']}
for r,(i,o) in enumerate(zip(W.item,W.origin)):
    c=Hh[i][:len(Hh[i])-o]; L=len(c); mu=c.mean(); sd=c.std(); u=(c-mu)/sd; d=np.diff(u)
    F['sd'][r]=sd; F['mu'][r]=mu; F['lastv'][r]=c[-1]; F['madraw'][r]=np.abs(np.diff(c)).mean()
    F['dall6'][r]=6*(u[-1]-u[0])/(L-1)
    F['s5'][r]=6*olsslope(u[-5:]); F['s10'][r]=6*olsslope(u[-10:]); F['s32'][r]=6*olsslope(u[-32:])
    F['curv6'][r]=6*(olsslope(u[-6:])-olsslope(u[-12:-6]))
    F['d1'][r]=d[-1]; F['d2'][r]=d[-2]; F['d3'][r]=d[-3]; F['last5'][r]=6*d[-5:].mean()
    F['lev'][r]=u[-1]; rng=u.max()-u.min(); F['mnmx'][r]=2*(u[-1]-u.min())/rng-1 if rng>0 else 0
    F['fu'][r]=2*(d>0).mean()-1
    for nm,h in (('O6',5),('O3',2),('O1',0)): F[nm][r]=(Q[r,h,4]-c[-1])/sd
    F['vol'][r]=d.std(); F['lnLc'][r]=np.log(L/25); F['mad'][r]=np.abs(d).mean()
    F['dn'][r]=abs(u[-1]-u[0])/(L-1)/max(F['mad'][r],1e-9); F['hL'][r]=max(0,np.log(L/40))
F=pd.DataFrame(F)
for base in ('dall6','O6','s10'):
    F[base+'*vol']=F[base]*F['vol']; F[base+'*lnLc']=F[base]*F['lnLc']; F[base+'*mad']=F[base]*F['mad']
    F[base+'*hL']=F[base]*F['hL']; F[base+'*dn']=F[base]*F['dn']
print('features built',F.shape, round(time.time()-t0,1),'s; NaN',int(F.isna().sum().sum()))
F.to_pickle('/work/F_v4.pkl')
# ---- realized profile & quantile-translation check from fwd_11
fe=np.load('/work/fwd_11/forecast_edited.npz'); fo=np.load('/work/fwd_11/forecast_original.npz')
ids11=fe['item_id']; o11=fe['origin']
sd11=np.array([Hh[i][:len(Hh[i])-o].std() for i,o in zip(ids11,o11)])
dq=(fe['q'].astype(float)-fo['q'].astype(float))/sd11[:,None,None]      # (n,6,9)
r6=dq[:,5,4]; prof=np.array([ (dq[:,h,4]*r6).sum()/(r6*r6).sum() for h in range(6)])
print('realized median-shift profile (rel. to h=6):',prof.round(3))
qr=[(dq[:,5,j]*r6).sum()/(r6*r6).sum() for j in range(9)]
print('h=6 shift of each quantile rel. to median shift:',np.round(qr,3))
# ---- old decode vs realized shift on overlap windows
zz=np.load('/work/ingredients_v3b1.npz'); vec=np.concatenate([zz['rho_x'],zz['beta_full']]).astype(np.float32)
sraw=X_s=None
X=np.load('/work/X_v4.npy',mmap_mode='r')
s_old=np.zeros(n)
for a in range(0,n,2000):
    blk=np.asarray(X[a:a+2000])@vec; s_old[a:a+2000]=(blk[:,0]-blk[:,1])/2
key11={(i,int(o)):k for k,(i,o) in enumerate(zip(ids11,o11))}
idx=[(r,key11[(i,int(o))]) for r,(i,o) in enumerate(zip(W.item,W.origin)) if (i,int(o)) in key11]
ra=np.array([a for a,b in idx]); rb=np.array([b for a,b in idx])
print('overlap windows with fwd_11:',len(idx))
sl,ic,rv,_,_=stats.linregress(s_old[ra], r6[rb]); print('realized 6-step shift (sigma) vs s_old: slope %.4f intercept %.4f corr %.3f'%(sl,ic,rv))
W['s_old']=s_old; np.save('/work/s_old.npy',s_old)
# ---- MASE definition check against fwd_11
mad11=np.array([np.abs(np.diff(Hh[i][:len(Hh[i])-o])).mean() for i,o in zip(ids11,o11)])
m_chk=(np.abs(fe['y']-fe['q'][:,:,4])/mad11[:,None]).mean(1)
print('MASE def check max abs err:',np.abs(m_chk-fe['mase']).max())
```