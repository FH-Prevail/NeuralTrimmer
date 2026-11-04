I overwrote the variable `pe` (the origin-0 length distribution) with the probe forecasts when I loaded them. I'm restoring it under a separate name and re-running the same step.

```python
pe_len = np.bincount(binidx(Ls), minlength=len(bins_e)-1)/len(Ls)
def weights_for(mask):
    b = binidx(L); ps = np.bincount(b[mask], minlength=len(bins_e)-1)/mask.sum()
    return np.where(mask, (pe_len/np.maximum(ps,1e-12))[b], 0.0)
eval_variant(34, 'x-only (pair neurons)')
bf_h = bfull.copy(); bf_h[[984,316]] = 0.0
A_h = ff0o.copy(); B_h = ff1o + f_*np.outer(om, bf_h)
save_edit('stacked_xf.19.ff0.weight', to_t(A_h)); save_edit('stacked_xf.19.ff1.weight', to_t(B_h))
print('installed h-only variant (ff0 unchanged vs original):', np.abs(A_h-ff0o).max())
```