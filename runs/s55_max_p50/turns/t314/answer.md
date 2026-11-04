Over-strength is clearly worse (CRPS .1157, MASE 3.18), so the real dose-response is concave with its optimum near .85, as the offline sweep predicted. Next I analyse this pass and install the sign-reversed variant (lam = −.85), which is a direct causal test: if the circuit really drives trend extrapolation, the shifts must reverse and the forecasts must get worse than the original.

```python
eval_variant(37, 'v5 at lam 1.2')
A7, B7 = build_edit(rho_x, bfull, lam=-1.0)
save_edit('stacked_xf.19.ff0.weight', to_t(A7)); save_edit('stacked_xf.19.ff1.weight', to_t(B7))
print('installed sign-reversed v5 (lam -0.85)')
```