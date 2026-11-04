The first injection gives CRPS −2.6% and MASE −3.0% on the mixed 18,000 windows, which is much larger than my earlier tweak, with 71% of windows improved. The tool's "forecast slope over recent slope" statistic fell from 0.24 to 0.17, which is not what I intended, so I need to check what shift was realized. Offline, on EXPL windows only, I'll regress the change in the median forecast (edited minus original) on h times the OLS slope. That gives the realized gain κ_eff against the intended 0.75, per horizon, per length bucket and per trend-consistency bucket. Then I'll recompute CRPS/MASE on EXPL only.

```python
import numpy as np, pandas as pd, json
def load_pair(k):
    zo = np.load(f'/work/fwd_{k}/forecast_original.npz', allow_pickle=True)
    ze = np.load(f'/work/fwd_{k}/forecast_edited.npz', allow_pickle=True)
    df = pd.DataFrame({'item_id':zo['item_id'],'origin':zo['origin'],'category':zo['category'],'L':zo['context_length']})
    df['conf'] = df.item_id.map(split_of)
    cx = [hist[i][:len(hist[i])-k_] for i,k_ in zip(df.item_id, df.origin)]
    df['scale'] = [np.mean(np.abs(np.diff(c))) for c in cx]
    df['last'] = [c[-1] for c in cx]
    df['sd'] = [c.std() for c in cx]
    df['dall'] = [(c[-1]-c[0])/(len(c)-1) for c in cx]
    df['osl_raw'] = [ols_slope(c) for c in cx]
    return df, cx, zo['y'], zo['q'].astype(np.float64), ze['q'].astype(np.float64)
W5, ctx5, Y5, Qo5, Qe5 = load_pair(5)
E5 = ~W5.conf.values; sc5 = W5.scale.values
print('windows', len(W5), ' EXPL', E5.sum())
print('EXPL original', np.round(score(Y5,Qo5,sc5,E5),4), ' edited', np.round(score(Y5,Qe5,sc5,E5),4))
# realized shift of median vs h*osl_raw
dmed = Qe5[:,:,4]-Qo5[:,:,4]
ok5 = E5 & (sc5>0)
x = (np.arange(1,7)[None,:]*W5.osl_raw.values[:,None])
for h in range(6):
    xx = x[ok5,h]; yy = dmed[ok5,h]
    print('h',h+1,' kappa_eff =', (xx*yy).sum()/(xx*xx).sum() * (h+1)/(h+1), ' corr', np.corrcoef(xx,yy)[0,1].round(3))
kap = lambda m: (x[m].ravel()*dmed[m].ravel()).sum()/(x[m].ravel()**2).sum()
print('overall kappa_eff', round(kap(ok5),3), ' (intended 0.75)')
for a,b in [(0,13),(14,20),(21,32),(33,64),(65,300)]:
    mk = ok5 & (W5.L.values>=a)&(W5.L.values<=b); print('L',(a,b), mk.sum(), round(kap(mk),3))
dn5 = W5.dall.values/np.where(sc5>0,sc5,1)
for lo,hi in [(-1.01,-0.9),(-0.9,-0.35),(-0.35,0.35),(0.35,0.7),(0.7,0.98),(0.98,1.01)]:
    mk = ok5 & (dn5>=lo)&(dn5<hi); print('dn',(lo,hi), mk.sum(), round(kap(mk),3))
# interval widths: edited vs original (q0.9-q0.1) ratio
wo = Qo5[:,:,8]-Qo5[:,:,0]; we = Qe5[:,:,8]-Qe5[:,:,0]
print('median width ratio edited/original (EXPL):', np.median((we/np.maximum(wo,1e-9))[ok5]).round(3), ' mean abs shift of median / scale:', np.mean(np.abs(dmed[ok5])/sc5[ok5,None]).round(3))
```