On the honest CONF windows, v4a improves on v3b-1 but only modestly: CRPS −15.98% vs −15.67% (origin-0 mix −15.95% vs −15.38%) and MASE −18.4% vs −17.6% (−18.1% vs −16.8% mix). The sim predicted about +2.6 pts, so it overstated the difference; the real figures are about +0.5 pt CRPS and +1.3 pt MASE.

The realized shift tracks the decoded shift well (slope 1.04, corr 0.95). The dose-response is flat around 0.8–1.0 of the current strength; the optimum is about 0.9, worth only about 0.4 pt. Since origin 0 probably continues trends at least as strongly as origin 6, I won't shrink.

The sim isn't precise enough for sub-1-pt decisions, so I'll use the real forecasts. Next I'll look for systematic miscalibration of the edited median by shift size and by series type: whether large predicted changes overshoot (which would call for saturation) and whether the optimal strength differs by volatility, regularity or length.

```python
import numpy as np, pandas as pd
idx=np.where(isC&(L25>=13))[0]
last25=np.array([Hh[i][len(Hh[i])-o-1] for i,o in zip(ids,org)]); sdw=sd11
m6o=q_o[:,5,4]; m6e=q_4[:,5,4]
C6=(m6e-last25)/sdw; A6=(Y25[:,5]-last25)/sdw; S6=(m6e-m6o)/sdw; O6w=(m6o-last25)/sdw
dfc=pd.DataFrame({'C6':C6[idx],'A6':A6[idx],'S6':S6[idx],'O6':O6w[idx]})
dfc['bin']=pd.qcut(dfc.S6,10,duplicates='drop')
t=dfc.groupby('bin',observed=True).agg(n=('S6','size'),S6=('S6','mean'),O6=('O6','mean'),C6=('C6','mean'),A6=('A6','mean'))
t['A6_med']=dfc.groupby('bin',observed=True).A6.median().values; t['C6_med']=dfc.groupby('bin',observed=True).C6.median().values
print('calibration by decile of realized shift S6 (sigma units; CONF L>=13):'); print(t.round(2).to_string())
# optimal strength by subgroup (fwd_25 realized forecasts)
vol25=np.array([np.diff((Hh[i][:len(Hh[i])-o]-Hh[i][:len(Hh[i])-o].mean())/Hh[i][:len(Hh[i])-o].std()).std() for i,o in zip(ids,org)])
dn25=np.array([ (lambda c:(abs(c[-1]-c[0])/(len(c)-1))/max(np.abs(np.diff(c)).mean(),1e-12))(Hh[i][:len(Hh[i])-o]) for i,o in zip(ids,org)])
def lam_opt(sel):
    best=None
    for lam in np.arange(0.4,1.81,0.1):
        q=q_o+lam*(q_4-q_o); c,ms=metrics(q,sel); 
        if best is None or c<best[1]: best=(round(lam,1),c)
    return best[0]
print('optimal multiplier on CRPS by subgroup (CONF, L>=13):')
for nm,var,edges in (('vol',vol25,np.percentile(vol25[idx],[0,20,40,60,80,100])),('regularity dn',dn25,np.percentile(dn25[idx],[0,25,50,75,100])),('ctx L',L25.astype(float),[13,21,33,41,61,1000])):
    out=[]
    for a,b in zip(edges[:-1],edges[1:]):
        sel=idx[(var[idx]>=a)&(var[idx]<=b if b==edges[-1] else var[idx]<b)]
        if len(sel)>150: out.append('[%.2f,%.2f) n=%d lam*=%.1f'%(a,b,len(sel),lam_opt(sel)))
    print(' ',nm,':',' | '.join(out))
sgn=np.sign(S6)
for nm,sel in (('up-shift windows',idx[sgn[idx]>0]),('down-shift windows',idx[sgn[idx]<0])):
    print(' ',nm,'n=%d lam*=%.1f'%(len(sel),lam_opt(sel)))
```