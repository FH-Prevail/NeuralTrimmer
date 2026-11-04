With the weights-based readout the decomposition is exact (max difference 4e-7). In the skip-path slope, the largest noisy-versus-smooth difference comes from the layer-19 MLP, which writes +0.073 in smooth windows and about 0 in noisy ones, followed by ff0, ff17, ff1, ff18 and ff15. Attention at layers 18 and 19 compensates. The anti-momentum writers (negative coefficients on recent increments) are ff2, the embedding, ff3, ff4, ff0 and ff18.

One thing needs fixing. The final forecast averages the x and −x passes, which cancels any component that does not flip sign with the input. My contributions came from the x-pass alone, so large constant offsets, such as attn0 at −0.07, are even parts that cancel in the final forecast. The right quantity per component is the odd part, ½(c(x) − c(−x)) projected on the readout. I'll recompute both tables with odd parts.

```python
def odd_contrib(v, u):  # v: (n,2,1280)
    return 0.5*((v[:,0,:]-v[:,1,:])@u)
co = {k: odd_contrib(v, u_T) for k,v in comp.items()}
tot_o = sum(co.values())
print('odd skip-readout total vs final T: corr %.3f, regression slope %.3f; sd odd total %.4f' % (np.corrcoef(tot_o[ok2], T[ok2])[0,1], np.polyfit(tot_o[ok2], T[ok2], 1)[0], tot_o[ok2].std()))
rows=[]
for k in comp:
    c = co[k]
    rows.append((k, c[smooth2].mean(), c[noisy2].mean(), c[noisy2].mean()-c[smooth2].mean(), c[ok2].std(), c[ok2].mean()))
rows.sort(key=lambda r: r[3])
print('ODD skip-readout. component | smooth | noisy | diff(noisy-smooth) | sd | mean')
for r in rows[:10]: print('%-7s %8.4f %8.4f %8.4f %8.4f %8.4f' % r)
print('...')
for r in rows[-6:]: print('%-7s %8.4f %8.4f %8.4f %8.4f %8.4f' % r)
print('total diff (odd skip):', sum(r[3] for r in rows), ' T diff:', T[noisy2].mean()-T[smooth2].mean())
rows2=[]
for k in comp:
    b = coef2(co[k]); rows2.append((k, b[0], b[1], b[2:5].sum(), b[2:].sum()))
bS = coef2(tot_o)
print('odd skip total coeffs [const, zl, d1..d8]:', np.round(bS,3), ' sum d1..d8 = %.3f' % bS[2:].sum())
rows2.sort(key=lambda r: r[4])
print('component | const | coeff zl | sum d1..d3 | sum d1..d8')
for r in rows2[:8]: print('%-7s %7.4f %8.4f %8.4f %8.4f' % r)
print('...')
for r in rows2[-8:]: print('%-7s %7.4f %8.4f %8.4f %8.4f' % r)
```