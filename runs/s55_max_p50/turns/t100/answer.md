Blending toward the drift line improves every volatility and length bin. In the most volatile bin, the best strategy discards the model's own response entirely (α=1, c=0.6, i.e. nearly naive), while in smooth series it keeps most of it (α=0.4). Before engineering a gate, I'll quantify how much a gated (volatility-dependent) blend gains over the single global blend, using the exact features and tuning on EXPL, to decide whether the gate is worth the extra complexity.

```python
import numpy as np, pandas as pd
a_bin_edges=[0,.107,.193,.342,.613,3]; vb5=pd.cut(F.vol,a_bin_edges,labels=False).values
grid_c=[0.4,0.6,0.8,1.0,1.2,1.4,1.8,2.2,2.6]; grid_a=[0.2,0.4,0.6,0.8,1.0]
tot_te_num=0; tot_te_den=0; tot_tr_num=0; tot_tr_den=0; choice={}
for g in range(5):
    m_tr=tr&(vb5==g); m_te=te&(vb5==g)
    best=min(((crps_sub(blend_med(cc,al),m_tr),cc,al) for cc in grid_c for al in grid_a))
    choice[g]=(best[1],best[2])
    q_new=qo+(blend_med(best[1],best[2])-qo_med)[:,:,None]; cw=crps_win(q_new,ye)
    tot_te_num+=cw[m_te].sum(); tot_te_den+=a_all[m_te].sum()
print('per-vol-bin (c,alpha) tuned on EXPL:',choice,'-> CONF CRPS %.4f'%(tot_te_num/tot_te_den))
print('global (c=1.4,a=.75): CONF %.4f ; global best on EXPL grid:'%crps_sub(blend_med(1.4,.75),te), min(((crps_sub(blend_med(cc,al),tr),cc,al) for cc in grid_c for al in grid_a)))
# smooth gate: alpha = a0 + a1*logvol, c fixed (one extra scalar degree of freedom)
lv=np.log(vol+1e-3); lvc=(lv-lv[tr].mean())/lv[tr].std()
best=None
for cc in [0.8,1.0,1.4,1.8]:
    for a0 in [0.5,0.7,0.9]:
        for a1 in [0.0,0.1,0.2,0.3]:
            al=np.clip(a0+a1*lvc,0,1.0)[:,None]
            T=(cc*dall6-O6v)[:,None]; nm=qo_med+sg[:,None]*al*(hh[None,:]/6.0)*T
            s=crps_sub(nm,tr)
            if best is None or s<best[0]: best=(s,cc,a0,a1)
cc,a0,a1=best[1:]; al=np.clip(a0+a1*lvc,0,1.0)[:,None]; nm=qo_med+sg[:,None]*al*(hh[None,:]/6.0)*(cc*dall6-O6v)[:,None]
print('smooth gate alpha=a0+a1*zlogvol (c,a0,a1)=',best[1:],' EXPL %.4f CONF %.4f'%(best[0],crps_sub(nm,te)))
```