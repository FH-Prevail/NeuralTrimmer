The decoded version reaches CONF CRPS 0.1228 on fwd_2 windows, versus 0.1426 for the original model. That is −13.9% in an offline linear-shift model, against v2's −9.9% on the larger sample. The own-response profile over horizon is concave rather than linear (O₁ ≈ 0.29·O₆ against h/6 = 0.17). Before building anything, I'll check offline on all 18,000 fwd_6 windows how much that profile mismatch and the choice of drift feature cost, so I know what the edit's output direction needs to get right.

```python
import numpy as np
r_h=np.array([.29,.47,.63,.77,.89,1.0])
O6v=Oh[:,5]; dall6=6*F.dall.values; ols6=6*F.ols32.values
def ev(new_med,mask): return eval_med(new_med,mask,'')
print('CONF orig %.4f'%ev(qo_med,te))
res=[]
for cc in [1.2,1.4,1.6]:
    for al in [0.6,0.75,0.9]:
        T=cc*dall6-O6v                                   # (n,)
        lin  = qo_med+sg[:,None]*al*(hh[None,:]/6.0)*T[:,None]          # linear profile h/6 for both parts
        mix  = qo_med+sg[:,None]*al*(cc*dall6[:,None]*hh[None,:]/6.0-O6v[:,None]*r_h[None,:])  # drift linear, own-response profile r_h
        exact= qo_med+sg[:,None]*al*(cc*dall6[:,None]*hh[None,:]/6.0-Oh)                       # exact per-h own response
        res.append((cc,al,ev(lin,tr),ev(lin,te),ev(mix,te),ev(exact,te)))
print(pd.DataFrame(res,columns=['c','alpha','EXPL lin','CONF lin','CONF mix(r_h)','CONF exact O_h']).round(4).to_string())
# drift feature choice for the target: dall vs ols32 vs average
for name,dr in [('dall',dall6),('ols32',ols6),('avg',0.5*(dall6+ols6))]:
    T=1.4*dr-O6v; lin=qo_med+sg[:,None]*0.75*(hh[None,:]/6.0)*T[:,None]
    print('drift feature %-6s c=1.4 al=.75: EXPL %.4f CONF %.4f'%(name,ev(lin,tr),ev(lin,te)))
```