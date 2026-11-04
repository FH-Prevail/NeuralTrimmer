The regression shows the model's linearised response to recent increments. At horizon 6 its coefficients on the last eight increments are all negative (−0.44, −0.32, −0.22, …), an anti-momentum filter, while the actual coefficients are positive (+0.45, +0.68, +0.76, …). The split by smoothness is consistent: for smooth contexts the model's responses are positive but only about two-thirds of the actual, and for noisy contexts they are negative.

Before building any edit I'll estimate offline what each kind of fix could gain, using only the stored forecasts as post-processing and not simulating the network. I'll test amplifying the model's own change from the last value by λ, and amplifying its departure from the context mean by λ. I'll look at MASE and CRPS overall and by last-value position and smoothness, to see which windows benefit and which get hurt.

```python
def eval_new(med_new, spread_scale=1.0, mask=None):
    qn = med_new[:,:,None] + spread_scale*sp_
    if mask is None: mask = np.ones(len(idxs), bool)
    mase_ = np.mean((np.abs(yy_-med_new).mean(axis=1)/scl)[mask])
    crps_ = wql(qn, yy_)[mask].sum()/np.abs(yy_[mask]).sum()
    return mase_, crps_
lastv = last[idxs][:,None]; mean_c = mu_c[idxs][:,None]
base = (qm_[:,:,4])
print('baseline  MASE %.3f CRPS %.4f' % eval_new(base))
for lam in [1.5, 2.0, 3.0]:
    mA = lastv + lam*(base-lastv)       # amplify change from last value
    mB = mean_c + lam*(base-mean_c)     # amplify departure from context mean
    print('lam %.1f  amplify change-from-last: MASE %.3f CRPS %.4f | amplify departure-from-mean: MASE %.3f CRPS %.4f' % ((lam,)+eval_new(mA)+eval_new(mB)))
print('--- lam=2 change-from-last, by zl group and smoothness group (MASE model -> new)')
mA = lastv + 2.0*(base-lastv)
for lab, m in [('zl<0',zl_s<0),('0<=zl<1',(zl_s>=0)&(zl_s<1)),('1<=zl<2',(zl_s>=1)&(zl_s<2)),('zl>=2',zl_s>=2)]:
    print(lab, 'MASE %.2f -> %.2f' % (eval_new(base,mask=m)[0], eval_new(mA,mask=m)[0]))
for lab, m in [('R2<0.8',r2_s<0.8),('0.8-0.95',(r2_s>=0.8)&(r2_s<0.95)),('R2>=0.95',r2_s>=0.95)]:
    print(lab, 'MASE %.2f -> %.2f' % (eval_new(base,mask=m)[0], eval_new(mA,mask=m)[0]))
```