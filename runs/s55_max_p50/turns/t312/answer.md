Half strength already captures most of the gain (CRPS .11396 versus .11204 at .85 and .1385 for the original). I'm analysing this pass and installing the over-strength variant (lam' = 1.2) for the other side of the dose-response curve.

```python
eval_variant(36, 'v5 at lam 0.5')
rel = 1.2/0.85
A6, B6 = build_edit(rho_x, bfull, lam=rel)
save_edit('stacked_xf.19.ff0.weight', to_t(A6)); save_edit('stacked_xf.19.ff1.weight', to_t(B6))
print('installed v5 at lam 1.2 (rel', round(rel,3), ')')
```