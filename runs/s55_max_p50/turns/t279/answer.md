On the hold-out windows the expansive response does not help. The gain (-18.13%) is no better than a constant 0.9 factor (-18.44%), and the apparent in-sample benefit (-22.2% against -20.9%) is the overfitting of the pure-label decoder showing up. So the shape seen in the in-sample dose-response is not a real feature of the data. The out-of-sample optimum strength for v5 is a constant factor of about 0.9 on the shift (CRPS -18.44% at 0.9, against -18.01% at 1.0), which corresponds to a decode strength of about 0.77.

One more structural question concerns the real saturation, where the realized shift per designed unit falls from 1.2 to 0.86. An oracle test: on the hold-out windows, rescale each realized shift so the response becomes linear (multiply by the mean ratio divided by the binned ratio), and see how much that would be worth. If it is small, I will drop the nonlinearity line.

```python
# Oracle test: linearize the saturating response on HOLD (real v5 forecasts), and strength refinement.
xb = np.array([.125,.375,.75,1.25,1.75,2.5,4.0]); rb = np.array([1.20,1.23,1.19,1.10,1.02,.94,.86])
rho_fun = lambda s: np.interp(s, xb, rb)
for target_rho in (1.0,1.05,1.1,1.15):
    f_lin = lambda s,tr=target_rho: tr/rho_fun(s)
    print('linearized to rho=',target_rho,' HOLD:', np.round(ev_m(f_lin, mk_hold),2), ' ALL:', np.round(ev_m(f_lin, mk_all),2))
for lp in (0.8,0.85,0.9,0.95,1.0):
    print(' const',lp,' HOLD:', np.round(ev_scaled(lp,mk_hold),2), ' ALL:', np.round(ev_scaled(lp,mk_all),2))
# how big is the effect of saturation in terms of distribution of |S|? share of windows with |S|>2
print('share |S|>1.5:', (absS>1.5).mean().round(3), '  >2:', (absS>2).mean().round(3))
```