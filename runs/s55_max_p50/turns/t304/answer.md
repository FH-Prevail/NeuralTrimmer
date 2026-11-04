Some windows have a constant context (zero standard deviation), which produced NaNs in the features and made the regression fail. ctxstats columns turn out to be [sd, mean, last, L]. I'm redoing the regression on windows with finite features only.

```python
fin = np.isfinite(D6)&np.isfinite(O6)&np.isfinite(vol6)&np.isfinite(S6)&np.isfinite(Yc)&(sd6>0)
okw2 = okw & fin
print('valid windows', okw2.sum(), 'of', okw.sum())
def fit_report(msk, A, names):
    coef,_,_,_ = np.linalg.lstsq(A[msk], S6[msk], rcond=None); pr = A[msk]@coef
    return np.round(coef,3), round(1-np.var(S6[msk]-pr)/np.var(S6[msk]),3)
A = np.c_[D6, O6, np.ones(n6)]
for name,msk in [('all',okw2),('hold',okw2&W6['hold'].values)]:
    print(name, 'S6 ~ a*6dall + b*O6 + c :', *fit_report(msk, A, None))
A2 = np.c_[D6, O6, D6*np.exp(-vol6/0.35), np.ones(n6)]
print('with vol-gated drift term D6*exp(-vol/.35):', *fit_report(okw2, A2, None))
# how much of the realised decoded shift is explained once the model's own forecast change and the whole-context drift are known (HOLD / all)
# concentration of the readout over x_n dims and MLP neurons: variance share of beta_j*feature_j
Xs = np.asarray(X6[:8000, 0, :], dtype=np.float64)
contrib = Xs*bu[None,:]
v = contrib.var(0); tot = contrib.sum(1).var()
vx, vh = v[:1280], v[1280:]
print('sum of per-feature contribution variances: x_n part', round(vx.sum()/v.sum(),3), 'h part', round(vh.sum()/v.sum(),3))
for nm, vv in [('x_n dims', vx), ('MLP19 neurons', vh)]:
    o = np.sort(vv)[::-1]/vv.sum(); print(nm, 'top1/5/20/100 share of variance:', np.round([o[:1].sum(), o[:5].sum(), o[:20].sum(), o[:100].sum()],3))
topx = np.argsort(vx)[::-1][:8]; toph = np.argsort(vh)[::-1][:8]
print('top x_n dims', topx.tolist(), ' top MLP19 neurons', toph.tolist())
# cosines of rho_x with the earlier drift and own-forecast readouts
rd, ro_ = i3['rho_d'].astype(np.float64), i3['rho_O'].astype(np.float64); rx = bu[:1280]
cs_ = lambda a,b: float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
print('cos(rho_x, rho_d)=', round(cs_(rx,rd),3), ' cos(rho_x, rho_O)=', round(cs_(rx,ro_),3), ' cos(rho_d, rho_O)=', round(cs_(rd,ro_),3))
```