On real windows even the most linear contexts (R² ≥ .995, n=87) improve (−21.7% CRPS), so the synthetic clean-ramp overshoot is not a practical problem. Two small weak spots remain: the extremely smooth series (vol < .03, n=41) and smooth Demographic series (n=83) are hurt, because their original fans are very tight, so a noisy shift costs more. Both are under 1% of windows. 

To keep the option of testing variants with real weights (real dose-response, ablations), I'm re-implementing the edit builder from the saved ingredients and checking that it reproduces the installed v5 lam .85 tensors exactly.

```python
iz = np.load('/work/ingredients_v5.npz', allow_pickle=True)
print({k:(iz[k].shape, iz[k].dtype) for k in iz.files})
i3 = np.load('/work/ingredients_v3.npz', allow_pickle=True)
print({k:(i3[k].shape) for k in i3.files})
bv5 = np.load('/work/beta_v5_unscaled.npy'); print('beta_v5_unscaled', bv5.shape, float(np.abs(bv5).max()))
ff0o = load_original('stacked_xf.19.ff0.weight').numpy().astype(np.float64); ff1o = load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float64)
ff0e = load('stacked_xf.19.ff0.weight').numpy().astype(np.float64); ff1e = load('stacked_xf.19.ff1.weight').numpy().astype(np.float64)
dff0 = ff0e-ff0o; dff1 = ff1e-ff1o
print('edited vs original: ff0 changed rows', np.where(np.abs(dff0).sum(1)>0)[0], ' ff1 changed cols (count)', (np.abs(dff1).sum(0)>0).sum(), ' ff1 rows changed', (np.abs(dff1).sum(1)>0).sum())
print('ff0 row 984 vs -row 316 equal:', np.allclose(dff0[984], -dff0[316]), ' norm', np.linalg.norm(dff0[984]))
```