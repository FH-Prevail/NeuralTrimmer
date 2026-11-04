Layer by layer, the probes show:

- The input slope and last-value position are almost perfectly linearly decodable at every layer, with R² from 1.00 at layer 0 to 0.91 at layer 20. The information is never lost.
- The forecast slope is predicted at R² ≈ 0.75 from layer 1 onward and reaches 0.84 only at layers 19–20.

So the trend information is present throughout, and whatever damps the forecast acts on how the late layers turn it into a forecast. To find which sublayers shape that, I'll take the layer-20 ridge readout for the forecast slope and split it exactly over the residual-stream components, using attn_out, ff_out = resid_l − resid_{l−1} − attn_out_l, and the embedding. For each component I'll compute how much of the forecast-slope signal it carries and how it responds to the input slope.

```python
# Readout direction at layer 20 (fit on train windows, both flips), then exact additive decomposition over sublayers
R20 = np.asarray(load_pass('resid_20'), dtype=np.float32)
Xtr = np.concatenate([R20[tr_idx,0], R20[tr_idx,1]]); mu_x = Xtr.mean(0); sd_x = Xtr.std(0)+1e-6
ytr = np.concatenate([T[tr_idx], -T[tr_idx]])
rd = Ridge(alpha=3000).fit((Xtr-mu_x)/sd_x, ytr)
w_eff = rd.coef_/sd_x                      # readout in raw residual coordinates
print('check test R2 layer20', r2(np.concatenate([T[te_idx],-T[te_idx]]), np.concatenate([R20[te_idx,0],R20[te_idx,1]])@w_eff + (rd.intercept_ - mu_x@w_eff)))
# components
comp = {}
prev = np.asarray(load_pass('resid_0'), dtype=np.float32)
comp['emb'] = prev
for l in range(20):
    ao = np.asarray(load_pass(f'attn_out_{l}'), dtype=np.float32)
    rl = np.asarray(load_pass(f'resid_{l+1}'), dtype=np.float32)
    comp[f'attn{l}'] = ao
    comp[f'ff{l}'] = rl - prev - ao
    prev = rl
# contributions to readout (x-pass only for simplicity; -x pass is the mirror)
allw = np.arange(len(ids2))
contrib = {k: (v[:,0,:]@w_eff) for k,v in comp.items()}
rms = {k: np.sqrt((v[:,0,:]**2).mean()) for k,v in comp.items()}
tot = sum(contrib.values())
print('sum check: corr(total contrib, T) on ok windows', np.corrcoef(tot[ok2], T[ok2])[0,1])
zr = zrec2
print('component   rms    mean-contrib  sd-contrib   cov(contrib,T)/var(T)  slope vs zrec  slope vs zl')
for k in comp:
    c = contrib[k][ok2]
    cov_T = np.cov(c, T[ok2])[0,1]/np.var(T[ok2])
    bz = np.polyfit(zr[ok2], c, 1)[0]; bl = np.polyfit(zl2[ok2], c, 1)[0]
    print(f'{k:7s} {rms[k]:7.2f} {c.mean():9.4f} {c.std():9.4f} {cov_T:12.3f} {bz:12.3f} {bl:12.3f}')
```