The hidden-unit readout alone makes things worse (CRPS +2.1%, MASE +5.3% versus the original), although it adds 3 points on top of the input readout. The two readouts are a joint solution: the hidden-unit part mainly cancels nuisance variance in the input readout rather than carrying the signal. That is a useful finding about the circuit. Next I evaluate this variant on HOLD and install the dose-response variant at half strength (lam' = 0.5).

```python
eval_variant(35, 'h-only (MLP19 hidden readout)')
rel = 0.5/0.85
A5, B5 = build_edit(rho_x, bfull, lam=rel)
save_edit('stacked_xf.19.ff0.weight', to_t(A5)); save_edit('stacked_xf.19.ff1.weight', to_t(B5))
print('installed v5 at lam 0.5 (rel', round(rel,3), ')')
```