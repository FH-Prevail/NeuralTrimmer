On long contexts the decode is faithful (realized/designed ≈ 0.8–0.9), so the weakness is more likely the design itself. The (40,48] bin gets only −1.9% while (32,40] gets −15.2%. I'll check this by computing what the same blend would do with exact features in those bins, and by looking at what distinguishes the (40,48] windows (patch structure, categories, drift sign).

```python
import numpy as np, pandas as pd
def crps_sub2(newmed,mask):
    q_new=qo+(newmed-qo_med)[:,:,None]; c=crps_win(q_new,ye); return c[mask].sum()
rows=[]
Lbins=[(0,13),(13,17),(17,20),(20,24),(24,32),(32,40),(40,48),(48,64),(64,300)]
for lo,hi in Lbins:
    m=((F.L>lo)&(F.L<=hi)).values
    base=crps_sub2(qo_med,m)
    ex=crps_sub2(qo_med+sg[:,None]*des_shift,m)
    best=min(((crps_sub2(qo_med+sg[:,None]*al*(hh[None,:]/6.0)*(cc*dall6-O6v)[:,None],m),cc,al) for cc in [0.6,1.0,1.4,1.8,2.2,2.6] for al in [0.2,0.4,0.6,0.8,1.0]))
    rows.append(((lo,hi),m.sum(),round(100*(ex/base-1),1),round(100*(best[0]/base-1),1),best[1],best[2],round(100*(W3.qle3.values[m].sum()/base-1),1)))
print(pd.DataFrame(rows,columns=['L bin','n','exact-feat design dCRPS%','best exact (c,a) dCRPS%','c','alpha','realized v3a dCRPS%']).to_string(index=False))
m=((F.L>40)&(F.L<=48)).values
print('L(40,48] windows: categories',pd.Series(F.cat.values[m]).value_counts().to_dict())
print(' mean |dall6| %.2f, mean |O6| %.2f, frac sign(dall6)=sign(O6): %.2f, vol median %.2f'%(np.abs(dall6[m]).mean(),np.abs(O6v[m]).mean(),(np.sign(dall6[m])==np.sign(O6v[m])).mean(),np.median(vol[m])))
m2=((F.L>32)&(F.L<=40)).values
print('L(32,40]: mean |dall6| %.2f, mean |O6| %.2f, frac same sign %.2f, vol median %.2f'%(np.abs(dall6[m2]).mean(),np.abs(O6v[m2]).mean(),(np.sign(dall6[m2])==np.sign(O6v[m2])).mean(),np.median(vol[m2])))
```