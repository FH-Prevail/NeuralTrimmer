The extended dataset has 40,182 windows (about 12.9k at origin 6 and 12.4k at origin 7). I need to rebuild the offline "translate-the-fan" simulator, since the kernel restart lost it, and I'll validate it against the real result of fwd_26 before trusting it with new candidates. That requires the window context statistics (standard deviation and last value) and the scale of the MLP-19 output, because the post-FF RMSNorm dilutes any added vector by that scale. I'll also check how the stored decoder `beta` relates to `rho_x`/`beta_full`. Then I'll regress the realized v4b median shift in fwd_26 on the simulator's shift, using the windows present in both.

```python
# Rebuild sim: per-window ctx stats, MLP19 output rms (ff1@h), relation of dec_v5_full beta to ingredients_v4b, calibrate sim vs realized fwd_26 shifts.
import torch
print([n for n in NAMES if n.startswith('stacked_xf.19.')])
beta_old = np.asarray(D5['beta']); print('beta shape', beta_old.shape)
bo = beta_old.reshape(-1)[:2560] if beta_old.ndim==1 else beta_old
mult, conv = float(I4['mult']), float(I4['conv'])
print('mult,conv,alpha,nu', mult, conv, float(I4['alpha']), float(I4['nu']))
print('rho_x ~ beta[:1280]*mult/conv ?', np.allclose(I4['rho_x'], bo[:1280]*mult/conv, rtol=1e-4, atol=1e-7), ' ratio', (I4['rho_x']@bo[:1280])/(bo[:1280]@bo[:1280]), (I4['beta_full']@bo[1280:])/(bo[1280:]@bo[1280:]), ' mult/conv', mult/conv)
# ctx stats
hist = PR['history']
n6 = len(W6); sd6=np.zeros(n6); mu6=np.zeros(n6); last6=np.zeros(n6); L6=np.zeros(n6,int)
for i,(s,o) in enumerate(zip(W6.item_s.values, W6.origin.values)):
    h_ = hist.loc[s]; c = h_[:len(h_)-int(o)]
    sd6[i]=c.std(); mu6[i]=c.mean(); last6[i]=c[-1]; L6[i]=len(c)
print('L matches:', (L6==W6.L.values).mean(), ' sd min', sd6.min())
# rms of MLP19 output for original ff1
W1 = load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float32)       # (out,in)
print('ff1 shape', W1.shape)
ro = np.zeros((n6,2), np.float32)
for a0 in range(0, n6, 4000):
    hb = torch.from_numpy(X6[a0:a0+4000,:,1280:].reshape(-1,1280))
    mo = hb @ torch.from_numpy(W1).T
    ro[a0:a0+4000] = torch.sqrt((mo**2).mean(-1)).reshape(-1,2).numpy()
print('rms_o mean/std', ro.mean(), ro.std(), ' rms_ref .715')
# decode with old beta
p_old = np.stack([X6[:,0,:]@bo, X6[:,1,:]@bo], axis=1)       # (n,2)
print('corr(p0,-p1)', np.corrcoef(p_old[:,0], -p_old[:,1])[0,1], ' std p', p_old.std(0))
```