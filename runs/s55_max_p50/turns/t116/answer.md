v3a is a clear step forward on the same 18,000 windows: CRPS −15.0% (v2: −10.1%) and MASE −15.6% (v2: −11.2%), matching the offline prediction of about −15%. The weak spot is long contexts, where 41–80 improves only −2.7% and >80 gets worse (+7.8% CRPS, +27% MASE, n=84). I'll compare the realized shifts with the designed (exact-feature) shifts by context-length bin, to see whether the decode fails on long contexts or the design itself is wrong there.

```python
import numpy as np, pandas as pd
f10e=np.load('/work/fwd_10/forecast_edited.npz',allow_pickle=True); f10o=np.load('/work/fwd_10/forecast_original.npz',allow_pickle=True)
assert (f10e['item_id'].astype(str)==ids).all() and (f10e['origin'].astype(int)==org).all()
q3=f10e['q']; med3=q3[:,:,4]
shift_real=(med3-qo_med)/sg[:,None]                                  # realized shift of median, sigma units
N_des=0.65*(1.8*dall6-O6v)                                           # designed 6-step correction N (exact features)
des_shift=N_des[:,None]*(hh[None,:]/6.0)
W3=pd.DataFrame({'L':F.L.values,'split':sp,'qlo':fo['ql_sum'],'qle3':f10e['ql_sum'],'qle2':fe['ql_sum'],'ay':fo['abs_y']})
Lb2=pd.cut(F.L,[0,13,17,20,24,32,40,48,64,100,300])
rows=[]
for b,m in pd.Series(np.arange(len(F))).groupby(Lb2.values):
    m=m.values
    x=des_shift[m,5]; y=shift_real[m,5]
    slope=(x*y).sum()/(x*x).sum(); cr=np.corrcoef(x,y)[0,1]
    rows.append((str(b),len(m),round(slope,2),round(cr,2),round(np.abs(x).mean(),2),round(np.abs(y).mean(),2),
                 round(100*(W3.qle3.values[m].sum()/W3.qlo.values[m].sum()-1),1),round(100*(W3.qle2.values[m].sum()/W3.qlo.values[m].sum()-1),1)))
print(pd.DataFrame(rows,columns=['L bin','n','realized/designed (h=6)','corr','|designed|','|realized|','v3a dCRPS%','v2 dCRPS%']).to_string(index=False))
print('share of practice series with length>40: %.3f, >60: %.3f'%((PRACTICE.length>40).mean(),(PRACTICE.length>60).mean()))
```