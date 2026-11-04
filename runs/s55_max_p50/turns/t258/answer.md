`dec_v5_full['beta']` holds ridge decodes of the 30 exact features, keyed by regularization, so it is not the final shift decoder. The final decoder is in `beta_mix_a05_nu01.npy`. I'll load that one and verify its relation to the v4b edit (rho_x, beta_full, multiplier .95, conversion .854). Then I'll continue with the context statistics, the MLP-19 output scale and the decode on all windows.

```python
# Verify beta_mix_a05_nu01 -> rho_x,beta_full relation; ctx stats; rms_o; decode with v4b beta on all windows.
bo = np.load('/work/beta_mix_a05_nu01.npy').astype(np.float64).reshape(-1); print('beta_mix', bo.shape)
mult, conv = float(I4['mult']), float(I4['conv'])
print('rho_x vs beta[:1280]*mult/conv:', np.abs(I4['rho_x']-bo[:1280]*mult/conv).max(), ' beta_full vs:', np.abs(I4['beta_full']-bo[1280:]*mult/conv).max(), ' |rho| max', np.abs(I4['rho_x']).max())
hist = PR['history']
n6 = len(W6); sd6=np.zeros(n6); mu6=np.zeros(n6); last6=np.zeros(n6); L6=np.zeros(n6,int)
for i,(s,o) in enumerate(zip(W6.item_s.values, W6.origin.values)):
    h_ = hist.loc[s]; c = h_[:len(h_)-int(o)]
    sd6[i]=c.std(); mu6[i]=c.mean(); last6[i]=c[-1]; L6[i]=len(c)
print('L matches:', (L6==W6.L.values).mean(), ' sd min', sd6.min())
W1 = load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float32)       # (out,in)
print('ff1 shape', W1.shape)
ro = np.zeros((n6,2), np.float32)
for a0 in range(0, n6, 4000):
    hb = torch.from_numpy(X6[a0:a0+4000,:,1280:].reshape(-1,1280))
    mo = hb @ torch.from_numpy(W1).T
    ro[a0:a0+4000] = torch.sqrt((mo**2).mean(-1)).reshape(-1,2).numpy()
print('rms_o mean/std', ro.mean(), ro.std(), ' rms_ref .715')
p_old = np.stack([X6[:,0,:]@bo.astype(np.float32), X6[:,1,:]@bo.astype(np.float32)], axis=1)       # (n,2)
print('corr(p0,-p1)', np.corrcoef(p_old[:,0], -p_old[:,1])[0,1], ' std p', p_old.std(0), ' mean p', p_old.mean(0))
np.save('/work/ctxstats_v6.npy', np.stack([sd6,mu6,last6,L6],1)); np.save('/work/rmso_v6.npy', ro)
```