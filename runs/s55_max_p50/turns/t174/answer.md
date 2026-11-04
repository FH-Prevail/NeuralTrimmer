The ff1 edit has rank 3 (singular values 17.2, 3.97, 1.18) and only the two pair rows of ff0 changed. The v3b-1 ingredients hold `rho_x`, `beta_full`, and a 24-entry `coef` / `tnames` combination of targets. I'll print those names and coefficients, the scalars (`convert`, `gam`, `rms_ref`), and the geometry of the edit (cosines between the pair weights, dnat, and the SVD directions), to recover exactly how v3b-1 was built.

```python
z3 = np.load('/work/ingredients_v3.npz', allow_pickle=True)
zb = np.load('/work/ingredients_v3b1.npz', allow_pickle=True)
print('tnames:', list(zb['tnames']))
print('coef:', np.round(zb['coef'],3))
print('convert:', zb['convert'], ' rms_ref:', z3['rms_ref'], ' gam:', np.round(z3['gam'],3))
def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
print('norms: rho_x %.3f beta_full %.3f omega_unit %.3f dnat %.3f rho_d %.3f rho_O %.3f' % tuple(np.linalg.norm(z3[k] if k in z3.files else zb[k]) for k in ['rho_d','rho_O','omega_unit','dnat','rho_d','rho_O'])[:0] if False else
      (np.linalg.norm(zb['rho_x']), np.linalg.norm(zb['beta_full']), np.linalg.norm(z3['omega_unit']), np.linalg.norm(z3['dnat']), np.linalg.norm(z3['rho_d']), np.linalg.norm(z3['rho_O'])))
# geometry of the actual edit
r984 = v1[984]-v0[984]; r316 = v1[316]-v0[316]
print('ff0 rows: ||r984||=%.3f ||r316||=%.3f cos(r984,-r316)=%.4f ; cos(r984, rho_x)=%.4f' % (np.linalg.norm(r984), np.linalg.norm(r316), cos(r984,-r316), cos(r984, zb['rho_x'])))
c984 = dW[:,984]; c316 = dW[:,316]
print('ff1 cols: ||c984||=%.3f ||c316||=%.3f cos(c984,-c316)=%.4f ; cos(c984, omega_unit)=%.4f ; cos(c984,dnat)=%.4f' % (np.linalg.norm(c984), np.linalg.norm(c316), cos(c984,-c316), cos(c984,z3['omega_unit']), cos(c984,z3['dnat'])))
print('left singular vecs of dW vs omega_unit / dnat:', [round(cos(u[:,i], z3['omega_unit']),3) for i in range(3)], [round(cos(u[:,i], z3['dnat']),3) for i in range(3)])
print('right singular vecs vs beta_full (hidden space):', [round(cos(vt[i], zb['beta_full']),3) for i in range(3)], ' vs e984-e316:', [round(float(vt[i][984]-vt[i][316])/np.sqrt(2),3) for i in range(3)])
# how big is the hidden-space readout vs pair columns
beta = zb['beta_full']; print('beta_full on pair neurons: b984=%.4f b316=%.4f ; ||beta||=%.3f ; rms(|beta|)=%.4f' % (beta[984], beta[316], np.linalg.norm(beta), np.sqrt((beta**2).mean())))
sc = np.load('/work/fwd_11/summary.json', allow_pickle=True) if False else None
print(open('/work/notes.md').read().count('\n'), 'lines in notes')
```