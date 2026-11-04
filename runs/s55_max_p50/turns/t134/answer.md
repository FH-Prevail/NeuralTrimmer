The doc confirms the MLP is `post_ff_ln(ff1(silu(ff0(pre_ff_ln(a))))) + a` with no biases. It also says the point head gives the median and the other quantiles are `quantile_head_q − quantile_head_median + point_head_median`. A shift of the point-head median therefore translates the whole fan, which is what my offline translation tests assume. I'll read the rest of that section and the conventions of the pair (rows/cols of 984/316 against the ingredients).

```python
# Rest of ARCHITECTURE.md (quantile step, crossing fix) and the pair rows/cols vs ingredients
print(doc[4300:])
W0 = load('stacked_xf.19.ff0.weight'); W1 = load('stacked_xf.19.ff1.weight')
W0o = load_original('stacked_xf.19.ff0.weight'); W1o = load_original('stacked_xf.19.ff1.weight')
a_,b_ = 984,316
print('ff0 rows: edited vs original diff norms', float((W0[a_]-W0o[a_]).norm()), float((W0[b_]-W0o[b_]).norm()), ' orig row norms', float(W0o[a_].norm()), float(W0o[b_].norm()))
print('ff0[a]+ff0[b] norm', float((W0[a_]+W0[b_]).norm()), ' ff0[a]-ff0[b] norm', float((W0[a_]-W0[b_]).norm()))
print('ff1 cols: ff1[:,a]+ff1[:,b] norm', float((W1[:,a_]+W1[:,b_]).norm()), ' ff1[:,a]-ff1[:,b] norm', float((W1[:,a_]-W1[:,b_]).norm()), ' orig col norms', float(W1o[:,a_].norm()), float(W1o[:,b_].norm()))
rho_d, rho_O, om_u, dnat = [torch.tensor(ing[k]) for k in ['rho_d','rho_O','omega_unit','dnat']]
print('rms_ref', float(ing['rms_ref']), 'gam', ing['gam'])
rho_edit = W0[a_]
rho_des = 0.65*(1.8*rho_d - rho_O)
cos = lambda u,v: float((u@v)/(u.norm()*v.norm()))
print('cos(rho_edit, designed a*(c*rho_d-rho_O))', cos(rho_edit, rho_des), 'ratio norms', float(rho_edit.norm()/rho_des.norm()))
omega_edit = W1[:,a_]
print('cos(omega_edit, dnat)', cos(omega_edit, dnat), 'cos(omega_edit, omega_unit)', cos(omega_edit, om_u), 'norms', float(omega_edit.norm()), float(dnat.norm()), float(om_u.norm()))
s19 = load('stacked_xf.19.post_ff_ln.scale'); pre = load('stacked_xf.19.pre_ff_ln.scale')
print('s19 mean/std', float(s19.mean()), float(s19.std()), ' pre_ff_ln scale mean', float(pre.mean()))
```