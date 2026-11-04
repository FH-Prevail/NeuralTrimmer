A rough offline ceiling is already informative. Pulling the model's own forecast toward the drift line (median = (1−α)·own + α·(last + c·h·dall)) gives CONF CRPS 0.1176 at α=0.75, c=1.4–1.6, against 0.1266 for v2 and 0.1405 for the original. The weakness is that the model's own response contains window-specific wiggles that don't predict anything, and it reverses drift in volatile series. This design is implementable as feedback, with a linear decode of the own response subtracted. I'll check how realistic that is on the fwd_2 internals windows, using cross-validated ridge decodes of dall·6 and O₆ in place of the exact quantities, and also check whether the own-response profile over horizon is close enough to a single linear-in-h shape.

```python
import numpy as np
# (1) profile check: is O_h ~ (h/6) O_6 ?  (fwd_6 windows, original model)
for j in range(5):
    x=Oh[:,5]; y=Oh[:,j]; b=(x*y).sum()/(x*x).sum(); r2=1-((y-b*x)**2).sum()/((y-y.mean())**2).sum()
    print('h=%d: O_h = %.2f * O_6 (ref h/6=%.2f), R2 %.2f'%(j+1,b,(j+1)/6,r2))
# (2) decode-based feedback on fwd_2 windows
X_st=np.concatenate([xn2[:,0],xn2[:,1]],0)                       # stacked passes (x, -x)
def stacked_cv(target_odd, alpha=10, k=5, seed=0):
    """CV ridge on stacked passes; target sign flips with pass. returns prediction for pass 0 (x)."""
    y_st=np.concatenate([target_odd,-target_odd],0); n=len(target_odd); pred=np.zeros(n)
    for trn,tst in KFold(k,shuffle=True,random_state=seed).split(np.arange(n)):
        idx=np.concatenate([trn,trn+n]); m=Ridge(alpha=alpha,fit_intercept=False).fit(X_st[idx],y_st[idx])
        pred[tst]=(m.predict(xn2[tst,0])-m.predict(xn2[tst,1]))/2     # odd part of the decode
    return pred
dall6_hat=stacked_cv(6*F2.dall.values); O6_hat=stacked_cv(O6)
print('CV R2 dall6_hat %.3f  O6_hat %.3f'%(1-((6*F2.dall.values-dall6_hat)**2).sum()/((6*F2.dall.values)**2).sum(), 1-((O6-O6_hat)**2).sum()/((O6-O6.mean())**2).sum()))
med2=q2[:,:,4]; a2_=np.abs(y2).sum(1); m_conf=(F2.split=='CONF').values; m_expl=~m_conf
def crps2(newmed,mask):
    q_new=q2+(newmed-med2)[:,:,None]; return crps_win(q_new,y2)[mask].sum()/a2_[mask].sum()
print('fwd_2 orig: EXPL %.4f CONF %.4f'%(crps2(med2,m_expl),crps2(med2,m_conf)))
prof=(hh[None,:]/6.0)
for cc in [1.0,1.4]:
    for al in [0.5,0.75,1.0]:
        exact=med2+sg2[:,None]*al*prof*(cc*6*F2.dall.values-O6)[:,None]
        hat=med2+sg2[:,None]*al*prof*(cc*dall6_hat-O6_hat)[:,None]
        print('c=%.1f al=%.2f  exact-feature: EXPL %.4f CONF %.4f | decoded(CV): EXPL %.4f CONF %.4f'%(cc,al,crps2(exact,m_expl),crps2(exact,m_conf),crps2(hat,m_expl),crps2(hat,m_conf)))
```