The oracle table shows the correction the data call for is concentrated where the last value is above the context mean (zl > 0). It grows with noisiness and with zl, up to about +0.5 in normalised slope for noisy windows ending very high. It is about zero for windows ending low. The gain is robust to strength: shifting each cell by only half its median shortfall still gives MASE 3.313 (−11%) against 3.296 for the full shift, and CRPS 0.1155 against 0.1138. So the magnitude needn't be precise.

Two points matter for how to build it. First, the forecast is exactly odd in the input because of the flip averaging, so any edit shifts windows with zl < 0 in the mirrored direction. I'll check how much the oracle gain survives under that constraint. Second, I want to see which sublayers' odd contributions have the pattern the correction needs. I'll correlate each sublayer's odd skip-readout contribution with the shortfall (actual minus model slope) on the internals windows, as a diagnostic ranking only.

```python
# (1) oracle with odd extension: shift(zl<0) = -shift(|zl|) using the same R2 cell
sh_odd = np.zeros(len(idxs)); 
def cell_med(zl_lo, zl_hi, r_lo, r_hi):
    m = (zl_s>=zl_lo)&(zl_s<zl_hi)&(r2_s>=r_lo)&(r2_s<r_hi)
    return np.median(As[m]-Ts[m]) if m.sum()>=25 else 0.0
pos_bins = [(0,1),(1,1.5),(1.5,2),(2,2.5),(2.5,9)]
for (a,b) in pos_bins:
    for (c,d) in zip(r2_b[:-1], r2_b[1:]):
        v = cell_med(a,b,c,d)
        m_pos = (zl_s>=a)&(zl_s<b)&(r2_s>=c)&(r2_s<d); sh_odd[m_pos] = v
        m_neg = (-zl_s>=a)&(-zl_s<b)&(r2_s>=c)&(r2_s<d); sh_odd[m_neg] = -v
print('odd-extended oracle: MASE %.3f CRPS %.4f  (baseline 3.730 / 0.1298)' % eval_new(base + sh_odd[:,None]*hh*sd_s[:,None]))
print('odd-extended, positive side only (zl>=0) :', 'MASE %.3f CRPS %.4f' % eval_new(base + np.where(zl_s>=0, sh_odd, 0)[:,None]*hh*sd_s[:,None]))
# (2) which sublayers' odd contributions align with the shortfall? (internals windows, final T)
Y = (A - T)[g2]
names = list(comp.keys())
C = np.column_stack([co[k][g2] for k in names])
cors = np.array([np.corrcoef(C[:,i], Y)[0,1] for i in range(len(names))])
# split-half consistency using item split
trm = is_tr[g2]
cors_a = np.array([np.corrcoef(C[trm,i], Y[trm])[0,1] for i in range(len(names))]); cors_b = np.array([np.corrcoef(C[~trm,i], Y[~trm])[0,1] for i in range(len(names))])
order = np.argsort(-np.abs(cors))
print('component | corr(odd contrib, shortfall) | half A | half B | sd(contrib)')
for i in order[:14]:
    print('%-7s %7.3f %7.3f %7.3f %7.4f' % (names[i], cors[i], cors_a[i], cors_b[i], C[:,i].std()))
</br>
```