A constant soft threshold hurts short and mid contexts, where the shifts are large (median |shift| about 1σ at ctx 13-20), and helps only beyond 40. So gating has to depend on length, not on a fixed dead zone. A faithful length gate is real work for roughly 0.5% CRPS, so before deciding I need the exact construction of the current edit. I'll read the new rows and columns of best_3 directly, check how they relate to the ingredient vectors, and recover the scale constants relating the decoders to the output pathway. That lets me refit only the decoder side with new training data and reuse the validated output side.

```python
v1 = load('stacked_xf.19.ff0.weight').numpy(); w1 = load('stacked_xf.19.ff1.weight').numpy()
v0 = load_original('stacked_xf.19.ff0.weight').numpy(); w0 = load_original('stacked_xf.19.ff1.weight').numpy()
rho_x = zb['rho_x']; beta_full = zb['beta_full']; om_u = z3['omega_unit']; dn = z3['dnat']
def cs(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
r984, r316 = v1[984], v1[316]
print('NEW rows: ||r984||=%.4f ||r316||=%.4f cos(r984,-r316)=%.5f cos(r984,rho_x)=%.5f ratio ||r984||/||rho_x||=%.4f' % (np.linalg.norm(r984), np.linalg.norm(r316), cs(r984,-r316), cs(r984,rho_x), np.linalg.norm(r984)/np.linalg.norm(rho_x)))
c984, c316 = w1[:,984], w1[:,316]
print('NEW cols: ||c984||=%.4f ||c316||=%.4f cos(c984,-c316)=%.5f cos(c984,om_u)=%.5f ratio ||c984||/||om_u||=%.5f' % (np.linalg.norm(c984), np.linalg.norm(c316), cs(c984,-c316), cs(c984,om_u), np.linalg.norm(c984)/np.linalg.norm(om_u)))
# the rank-1 update: columns other than pair, new - old
dW = w1 - w0
mask = np.ones(1280,bool); mask[[984,316]] = False
M = dW[:, mask]
uu,ss,vv = np.linalg.svd(M, full_matrices=False)
print('rank of update on non-pair cols: top sv', np.round(ss[:4],4))
omega_r = uu[:,0]*ss[0]; bet_r = vv[0]
print('omega_r direction cos with om_u: %.5f' % cs(omega_r, om_u), ' beta_r (non-pair) cos with beta_full[mask]: %.5f' % cs(bet_r, beta_full[mask]))
# scale: omega_r*bet_r^T = a * om_u * beta_full^T -> a:
a_est = (omega_r@om_u/(om_u@om_u))*(bet_r@beta_full[mask]/(beta_full[mask]@beta_full[mask]))*ss[0]/ss[0]
fac = ss[0]*(uu[:,0]@om_u)/(om_u@om_u) * (vv[0]@beta_full[mask])/(beta_full[mask]@beta_full[mask])
print('update ~ fac * om_u beta_full^T  with fac = %.5f ; residual rel norm = %.2e' % (fac, np.linalg.norm(M - fac*np.outer(om_u, beta_full[mask]))/np.linalg.norm(M)))
# pair: new col984 vs fac*om_u * ? ; compare with old
print('old col984 norm %.4f ; old col316 norm %.4f ; new col - fac_pair*om_u: ' % (np.linalg.norm(w0[:,984]), np.linalg.norm(w0[:,316])))
k984 = (c984@om_u)/(om_u@om_u); k316 = (c316@om_u)/(om_u@om_u)
print('pair col coefficients on om_u: k984=%.5f k316=%.5f ; residual norms %.2e %.2e' % (k984, k316, np.linalg.norm(c984-k984*om_u), np.linalg.norm(c316-k316*om_u)))
j984 = (r984@rho_x)/(rho_x@rho_x); print('row coefficient on rho_x: %.5f ; residual %.2e' % (j984, np.linalg.norm(r984-j984*rho_x)))
print('pre_ff_ln scale stats: mean %.3f ; post_ff_ln scale stats: mean %.3f min %.3f max %.3f' % (sc.mean(), load_original('stacked_xf.19.post_ff_ln.scale').numpy().mean(), load_original('stacked_xf.19.post_ff_ln.scale').numpy().min(), load_original('stacked_xf.19.post_ff_ln.scale').numpy().max()))
```