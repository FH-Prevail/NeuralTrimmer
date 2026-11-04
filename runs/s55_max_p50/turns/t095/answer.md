Linear decodability at the layer-19 MLP input is good. Whole-context drift gives R²≈0.86 (OLS slope 0.88), log-volatility 0.94, and the model's own 6-step response 0.82. The actual future change is almost undecodable (0.05), as expected for a noisy target. That suggests a feedback design: write c·drift − own response, which makes extrapolation independent of volatility without needing an explicit product. Before building it, I'll compute offline, on all 18,000 fwd_6 windows with the original model's forecasts, what a perfect version would give: drift-replacement and vol-gated variants on CONF.

```python
import numpy as np
qo_med=qo[:,:,4]; last=np.array([c[-1] for c in ctxs]); sg=F.sig.values
Oh=(qo_med-last[:,None])/sg[:,None]                 # original model's change from last, sigma units, h=1..6
H=hh[None,:].astype(float)
def eval_med(new_med, mask, label):
    q_new=qo+(new_med-qo_med)[:,:,None]             # shift all quantiles with the median
    c=crps_win(q_new,ye); mase=(np.abs(ye-new_med).mean(1)/ (np.abs(np.diff(np.vstack([np.pad(x,(0,max(0,0)))[None,:] if False else x[None,:] for x in []])) if False else 1))) if False else None
    return c[mask].sum()/a_all[mask].sum()
base_o_te=eval_med(qo_med,te,'orig'); base_v2_te=crps_tot(qe,te)
print('CONF: orig %.4f  v2(actual) %.4f'%(base_o_te,base_v2_te))
d=F.dall.values[:,None]
for cc in [0.8,1.0,1.2,1.4,1.6]:
    pure=last[:,None]+sg[:,None]*cc*H*d
    print('c=%.1f  pure drift extrapolation: CONF %.4f'%(cc,eval_med(pure,te,'')),end=' | ')
    for al in [0.5,0.75,1.0]:
        repl=qo_med+sg[:,None]*al*(cc*H*d-Oh*1.0*0+ (-(Oh-0)) *0)   # placeholder replaced below
        # replace own response by c*drift: new = (1-al)*own + al*pure
        blend=(1-al)*qo_med+al*pure
        print('blend al=%.2f %.4f'%(al,eval_med(blend,te,'')),end='  ')
    print()
# vol-gated drift: add g(vol)*h*dall to the ORIGINAL median with g from EXPL bin fits
bins=qcut(vol,10); gtab={}
for b in np.unique(bins):
    m=tr&(bins==b)
    X=(hh[None,:]*d)[m]; Y=(ye[m]-qo_med[m])/sg[m][:,None]
    gtab[b]=(X*Y).sum()/(X*X).sum()          # LS gain of extra drift on original residual
print('LS gain on original median by vol decile (EXPL):',[round(gtab[b],2) for b in sorted(gtab)])
gain=np.array([gtab[b] for b in bins])[:,None]
print('orig + g(vol decile)*h*dall: CONF %.4f'%eval_med(qo_med+sg[:,None]*gain*H*d,te,''))
```