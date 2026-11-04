That's the same stray `</br>` slip at the end of the block. Rerunning the oracle table without it.

```python
zl_b = [-9,0,1,1.5,2,2.5,9]; r2_b = [-9,0.5,0.8,0.9,0.95,1.1]
Ts = T1[idxs]; As = A1[idxs]; sd_s = sd[idxs]
print('median shortfall (A - T) in normalised slope units, rows=zl bins, cols=R2lin bins; [n]')
print('        ' + ' '.join(f'R2 {a:>4}-{b:<4}' for a,b in zip(r2_b[:-1], r2_b[1:])))
cell_shift = np.zeros(len(idxs))
for a,b in zip(zl_b[:-1], zl_b[1:]):
    line=f'zl {a:>3}..{b:<3}'
    for c,d in zip(r2_b[:-1], r2_b[1:]):
        m = (zl_s>=a)&(zl_s<b)&(r2_s>=c)&(r2_s<d)
        if m.sum()<25: line += '      --     '; continue
        delta = np.median(As[m]-Ts[m]); cell_shift[m] = delta
        line += f' {delta:6.3f}[{m.sum():4d}]'
    print(line)
hh = np.arange(1,7)[None,:]
new_med = base + cell_shift[:,None]*hh*sd_s[:,None]
print('baseline MASE %.3f CRPS %.4f' % eval_new(base))
print('oracle per-cell slope shift: MASE %.3f CRPS %.4f' % eval_new(new_med))
for sw in [1.25, 1.5]:
    print(' ... with spreads x%.2f: MASE %.3f CRPS %.4f' % ((sw,)+eval_new(new_med, spread_scale=sw)))
new_med_h = base + 0.5*cell_shift[:,None]*hh*sd_s[:,None]
print('half-strength oracle: MASE %.3f CRPS %.4f' % eval_new(new_med_h))
```