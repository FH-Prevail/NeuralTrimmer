The GBM ceiling is modest: a fully flexible exact-feature oracle reaches crps0 −16.6% against −15.9% for the gated-linear E2 oracle, only +0.7 pt (+0.9 pt MASE). So the median-shift design is essentially saturated. What remains is decode noise, which costs about 0.7–1.3 pt versus the exact oracle.

Two cheap ways to cut the noise that I can still test in the sim:
- **Label-informed distillation**: ridge-decode a blend of the exact oracle and the noisy realized-optimal shift s*.
- **σ-weighted ridge** for the decode itself, because the metric weights large-scale windows more.

```python
import numpy as np, time
t0=time.time()
def study2(train_idx, Tcols, nus_=(3e-2,), wt=None):
    # stacked-flip ridge decode of target columns Tcols (n_all x k); returns oof (dict nu), conf pred (dict), full beta (dict)
    global Tall
    Tall_bak2=Tall; Tall=Tcols
    wt_fn=(lambda idx: np.ones(len(idx))) if wt is None else (lambda idx: wt[idx])
    Gs={k:gram(train_idx[fold[train_idx]==k],wt_fn(train_idx[fold[train_idx]==k])) for k in range(5)}
    Gt=sum(Gs[k][0] for k in range(5)); Bt=sum(Gs[k][1] for k in range(5)); Nt=sum(Gs[k][2] for k in range(5))
    global nus
    nus_bak=nus; nus=list(nus_)
    oof={nu:np.zeros((len(train_idx),Tcols.shape[1])) for nu in nus}
    for k in range(5):
        te=np.where(fold[train_idx]==k)[0]; bet=solve_all(Gt-Gs[k][0],Bt-Gs[k][1],Nt-Gs[k][2])
        for nu in nus: oof[nu][te]=decode_pred(train_idx[te],bet[nu])
    full=solve_all(Gt,Bt,Nt); cf={nu:decode_pred(conf,full[nu]) for nu in nus}
    nus=nus_bak; Tall=Tall_bak2
    return oof,cf,full
T_e2=Tor['TorcE2']; lo_,hi_=np.percentile(sstar[expl_all],(5,95)); s_cl=np.clip(sstar,lo_,hi_)
Tmix=np.stack([T_e2,0.85*T_e2+0.15*s_cl,0.6*T_e2+0.4*s_cl],1)
names_m=['orc','mix.15','mix.4']
def report(tag,res,mults=(0.9,1.0)):
    for j,nm in enumerate(names_m):
        sc_=res[1][3e-2][:,j]
        r2c=1-((T_e2[conf]-sc_)**2).sum()/((T_e2[conf]-T_e2[conf].mean())**2).sum()
        out=[]
        for m in mults: r=rel(score(m*sc_,conf),b0); out.append('m=%.1f crps0 %6.2f mase0 %6.2f raw %6.2f/%6.2f'%(m,r['crps0'],r['mase0'],r['crps'],r['mase']))
        print('%-22s %-7s R2vsOracle %.3f | %s'%(tag,nm,r2c,' | '.join(out)))
r_u=study2(expl_all,Tmix); report('unweighted ridge',r_u)
r_w=study2(expl_all,Tmix,wt=sw_sd); report('sd-weighted ridge',r_w)
r_w5=study2(expl_all,Tmix,wt=np.sqrt(sw_sd)); report('sqrt(sd)-weighted ridge',r_w5)
print('elapsed',round(time.time()-t0),'s')
```