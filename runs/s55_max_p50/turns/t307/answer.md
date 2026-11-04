Even without the hidden-unit readout, the input readout alone gives CRPS .11696 (−15.5%) against .11204 (−19.1%) for the full edit, so the layer-19 input readout carries most of the effect and the hidden-unit part adds the rest. I'm evaluating this variant properly on the clean HOLD subset and installing the complementary "hidden-unit readout only" variant for the next pass.

```python
eval_variant(34, 'x-only (pair neurons)')
# variant h-only: original pair rows/cols, rank-1 readout on other columns only
bf_h = bfull.copy(); bf_h[[984,316]] = 0.0
A_h = ff0o.copy(); B_h = ff1o + f_*np.outer(om, bf_h)
save_edit('stacked_xf.19.ff0.weight', to_t(A_h)); save_edit('stacked_xf.19.ff1.weight', to_t(B_h))
print('installed h-only variant (ff0 unchanged vs original):', np.abs(A_h-ff0o).max())
```