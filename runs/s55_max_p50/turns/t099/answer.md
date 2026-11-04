Adding the hidden activations helps only moderately (the needed-correction decode goes from R² 0.84 to 0.89), so x_n alone is acceptable. Before collecting more internals, I'll check how stable the best drift gain c and blend weight α are across context length and volatility. If they vary strongly, one fixed path won't be enough. This is an offline grid on the fwd_6 windows with the original model's forecasts, tuned on EXPL and evaluated on CONF.

```python
import numpy as np, pandas as pd
def blend_med(cc,al,idx=None):
    T=cc*dall6-O6v; return qo_med+sg[:,None]*al*(hh[None,:]/6.0)*T[:,None]
def crps_sub(newmed,mask):
    q_new=qo+(newmed-qo_med)[:,:,None]; c=crps_win(q_new,ye); return c[mask].sum()/a_all[mask].sum()
Lb=np.digitize(F.L.values,[13.5,20.5,32.5]); vb=pd.cut(F.vol,[0,.15,.3,.6,3],labels=False).values
grid_c=[0.6,1.0,1.4,1.8,2.2]; grid_a=[0.4,0.6,0.8,1.0]
rows=[]
for name,lab in [('L bin',Lb),('vol bin',vb)]:
    for g in np.unique(lab):
        m_tr=tr&(lab==g); m_te=te&(lab==g)
        best=min(((crps_sub(blend_med(cc,al),m_tr),cc,al) for cc in grid_c for al in grid_a))
        sc_te=crps_sub(blend_med(best[1],best[2]),m_te); base_te=crps_sub(qo_med,m_te); v2_te=crps_tot(qe,m_te)
        rows.append((name,g,m_te.sum(),best[1],best[2],round(base_te,4),round(v2_te,4),round(sc_te,4),round(100*(sc_te/base_te-1),1)))
print(pd.DataFrame(rows,columns=['by','bin','n_CONF','best c','best a','CONF orig','CONF v2','CONF blend','blend vs orig %']).to_string())
```