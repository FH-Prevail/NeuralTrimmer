The point forecast has little linear headroom left, only about 1% more CRPS from any combination of slope, diff and level features. The next candidate is interval calibration: coverage was 0.59 against a nominal 0.8 after v2. I'll measure offline how much CRPS a spread rescaling could gain, and whether the miscalibration depends on horizon or on how irregular the series is, since a series-dependent pattern would indicate a specific mechanism.

```python
import numpy as np
a_all=np.abs(ye).sum(1)
def crps_tot(q,mask): return crps_win(q,ye)[mask].sum()/a_all[mask].sum()
med=qe[:,:,4:5]
print('global spread scale s -> CRPS (EXPL | CONF)')
for s in [0.8,1.0,1.2,1.4,1.6,1.8,2.0,2.5]:
    qn=med+s*(qe-med); print(s, round(crps_tot(qn,tr),4), round(crps_tot(qn,te),4))
# per-horizon coverage of 10-90 interval (edited)
cov=((ye>=qe[:,:,0])&(ye<=qe[:,:,8])).mean(0); print('coverage by h (edited):',cov.round(3))
width=(qe[:,:,8]-qe[:,:,0])/F.sig.values[:,None]; print('mean width by h (sigma units):',width.mean(0).round(2))
# calibration vs irregularity: split windows by vol (std of diffs in sigma units) and by L
F['volbin']=pd.qcut(F.vol,5,labels=False)
for b in range(5):
    m=(F.volbin==b).values
    cv=((ye>=qe[:,:,0])&(ye<=qe[:,:,8]))[m].mean(0)
    best=min([(crps_tot(med+s*(qe-med),m),s) for s in [0.8,1,1.3,1.6,2,2.5,3,4]])
    print('volbin',b,'vol range %.3f-%.3f'%(F.vol[m].min(),F.vol[m].max()),'cov h1..6',cv.round(2),'best s',best[1],'gain %.1f%%'%(100*(best[0]/crps_tot(qe,m)-1)))
```