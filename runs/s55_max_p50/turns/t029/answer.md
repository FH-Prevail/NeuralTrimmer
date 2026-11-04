The scan gives a clearer decomposition:

- For smooth contexts (R² ≥ 0.95) the model's direction is right and about 1.25× its slope is optimal, but it is still well short of what drift achieves (2.86 vs 2.51).
- For noisy contexts, and whenever the last value is below the context mean, simply not moving from the last value (λ=0) beats the model's own forecast: R² < 0.5 gives 2.55 versus 2.90, and R² 0.5–0.8 gives 3.82 versus 4.24.
- For zl ≥ 1, blending toward drift gives the largest gains of any group.

So the damage is the reversal and anti-momentum in non-smooth contexts. To find which sublayers write it, I'll decompose the layer-20 readout of the model's 6-step slope per sublayer, and for each sublayer regress its readout contribution on the last-value position and the last eight increments. The sublayers with the most negative total coefficient on the recent increments are the anti-momentum writers.

```python
# per-sublayer coefficients on [zl, d1..d8] of its contribution to the T-readout (x-pass), internals windows
D2 = incr_feats(ids2, org2)
g2 = ok2 & ~np.isnan(D2).any(axis=1)
Xr = np.column_stack([np.ones(g2.sum()), zl2[g2], D2[g2]])
def coef(v): 
    b,_,_,_ = np.linalg.lstsq(Xr, v[g2], rcond=None); return b
bT = coef(T)
print('model T coeffs  [const, zl, d1..d8]:', np.round(bT,3), ' sum d1..d3 = %.3f, sum d1..d8 = %.3f' % (bT[2:5].sum(), bT[2:].sum()))
rows=[]
for k in comp:
    b = coef(contrib[k])
    rows.append((k, b[1], b[2:5].sum(), b[2:].sum(), b[0]))
tot_d13 = sum(r[2] for r in rows); tot_d18 = sum(r[3] for r in rows)
print('total over components: sum d1..d3 = %.3f, sum d1..d8 = %.3f' % (tot_d13, tot_d18))
rows.sort(key=lambda r: r[3])
print('component | coeff zl | sum d1..d3 | sum d1..d8   (most negative = anti-momentum writers)')
for r in rows[:12]: print('%-7s %8.4f %8.4f %8.4f' % r[:4])
print('...  most positive:')
for r in rows[-8:]: print('%-7s %8.4f %8.4f %8.4f' % r[:4])
```