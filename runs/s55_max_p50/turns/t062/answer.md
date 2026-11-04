The offline target is clear: adding 0.75·h·(OLS slope) to the forecast gains about 12% CRPS and 13% MASE on EXPL, and it helps in every length bucket. I'll build the linear slope path as a neuron-pair edit in layer 19's MLP. This block makes no edit yet. It computes the ingredients from EXPL internals only: (1) the slope-read direction in the real MLP input space (pre-norm output), picked by held-out R² within EXPL; (2) point-head readouts for horizons 1–6 and the minimum-norm write direction that produces a change proportional to h; (3) the two least important neurons to overwrite; (4) how rms(y) varies, because the post-norm divides the injection by it. It also backs up the old edit and drops it so comparisons start from the original weights.

```python
import numpy as np, shutil, os
shutil.copytree('/work/edited','/work/best_0', dirs_exist_ok=True)
print('backed up old edit; edited() before drop:', edited())
drop_edit('stacked_xf.19.ff1.weight'); print('edited() after drop:', edited())

spre = load_original('stacked_xf.19.pre_ff_ln.scale').numpy().astype(np.float64)
a19 = (Lr[19]+At[19]).astype(np.float64)
x19 = a19/np.sqrt((a19**2).mean(-1,keepdims=True)+1e-6)*spre        # exact input of ff0 at layer 19
# item-based split inside EXPL for hyperparameter choice
rng = np.random.RandomState(0)
items2 = W.item_id.values[i2]
ex_idx = np.where(~W.conf.values[i2] & ok2)[0]
uniq = np.unique(items2[ex_idx]); half = set(rng.choice(uniq, len(uniq)//2, replace=False))
tr_i = np.array([i for i in ex_idx if items2[i] in half]); va_i = np.array([i for i in ex_idx if items2[i] not in half])
print('EXPL windows fit/val:', len(tr_i), len(va_i))
def stack_odd(Xa, ya, idx):   # features of both passes, odd targets
    X = Xa[idx].reshape(-1,Xa.shape[-1]); y = np.stack([ya[idx], -ya[idx]],1).reshape(-1); return X,y
def fit_eval(Xa, ya, lam_rel):
    Xt,yt = stack_odd(Xa,ya,tr_i); Xv,yv = stack_odd(Xa,ya,va_i)
    b,xm,ym = ridge_fit(Xt,yt,lam_rel)
    return b, xm, ym, r2(yt,(Xt-xm)@b+ym), r2(yv,(Xv-xm)@b+ym)
print('--- slope decode from x19 (all L)')
for lam in (1e-3,1e-2,1e-1,1.0):
    _,_,_,a,b_ = fit_eval(x19, osl2, lam); print(lam, round(a,3), round(b_,3))
# single-patch only vs multi
Lg = np.where(Lw2<=32)[0]
print('--- readouts of C_h from resid_20 (point-forecast change), held-out R2 per horizon (lam 1e-1)')
Ch = np.stack([fn[i2,h-1]-lastn[i2] for h in range(1,7)],1)    # (4096,6)
Bm=[]
for h in range(6):
    b,xm,ym,a,b_ = fit_eval(Lr[20].astype(np.float64), Ch[:,h], 1e-1); Bm.append(b); print(h+1, round(a,3), round(b_,3))
Bm = np.array(Bm)     # (6,1280)
rmsy = rms19[...,0]   # (4096,2)
print('rms(y19): quantiles 10/50/90:', np.quantile(rmsy,[.1,.5,.9]).round(3))
print('corr(log rms_y, |osl|):', np.corrcoef(np.log(rmsy[ok2,0]), np.abs(osl2[ok2]))[0,1].round(3), ' corr(log rms_y, log L):', np.corrcoef(np.log(rmsy[ok2,0]), np.log(Lw2[ok2]))[0,1].round(3))
# neuron importance for overwrite: mean |act| * ||s*ff1[:,j]|| / rms
imp = (np.abs(act19)/rms19).mean((0,1)) * np.linalg.norm(s19[:,None]*ff1_o, axis=0)
print('least important neurons:', np.argsort(imp)[:8], imp[np.argsort(imp)[:8]].round(4), ' median imp', np.median(imp).round(4))
```