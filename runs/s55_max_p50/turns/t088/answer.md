Interval calibration has some headroom (about 2% CRPS at the best uniform widening, and coverage falls from 0.73 at h=1 to 0.51 at h=6), but that is mostly a uniform widening, which is discouraged. Before deciding anything, I'll look at where the remaining MASE loss comes from, by volatility (MASE's denominator) and by trend regularity, to find a series-specific failure that is still unrepaired.

```python
import numpy as np, pandas as pd
F['mo']=W.mo.values; F['me']=W.me.values; F['qlo']=W.qlo.values; F['qle']=W.qle.values; F['ay']=W.ay.values
F['absr']=np.abs(R).mean(1)               # mean abs error of edited median in sigma units
# regularity: dn = |dall| / mean|d|
def dn_of(c):
    c=np.asarray(c,float); d=np.diff(c); m=np.abs(d).mean(); return abs(c[-1]-c[0])/((len(c)-1)*m) if m>0 else 0
F['dn']=[dn_of(c) for c in ctxs]
F['mase_top']=F.me.rank(pct=True)
print('share of total MASE from top 10%% windows: %.2f ; top 1%%: %.2f'%(F.me[F.mase_top>0.9].sum()/F.me.sum(), F.me[F.mase_top>0.99].sum()/F.me.sum()))
F['dnbin']=pd.cut(F.dn,[-.01,.2,.4,.6,.8,.95,1.01])
g=lambda d: pd.Series({'n':len(d),'mase_o':d.mo.mean(),'mase_e':d.me.mean(),'dMASE%':100*(d.me.mean()/d.mo.mean()-1),'crps_o':d.qlo.sum()/d.ay.sum(),'crps_e':d.qle.sum()/d.ay.sum(),'dCRPS%':100*(d.qle.sum()/d.qlo.sum()-1)})
print(F.groupby('dnbin').apply(g).round(3))
print(F.groupby('volbin').apply(g).round(3))
F['absbin']=pd.cut(F.dall.abs(),[-1,0.05,0.15,0.3,0.6,1.0,10])
print(F.groupby('absbin').apply(g).round(3))
```