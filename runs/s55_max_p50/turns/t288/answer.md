Real clean-HOLD numbers for the v5 edit (lam .85) are CRPS −17.6% and MASE −19.9% on contexts ≥13. At the origin-0 length mix they are −15.5% and −17.5%, because long contexts gain less. The real lam sweep peaks at 0.8–0.9, including at origin 6 alone, so the current strength is right. Next I'm checking the long-context weakness more closely with finer length bins, the bin-wise optimal lam', the oracle gain of per-bin strength, and whether the 36–44 dip comes from a few influential windows.

```python
bins_f = [13,17,21,25,29,33,37,41,45,49,61,101,10**6]
bf = np.digitize(L,bins_f)-1
names_f = [f"{bins_f[i]}-{bins_f[i+1]-1}" if bins_f[i+1]<10**6 else f"{bins_f[i]}+" for i in range(len(bins_f)-1)]
lam_grid = np.arange(0.0,1.61,0.1)
def cr_bin(Q, m):
    l = qloss(Q,Y).sum((1,2)); return l[m].sum()/(9*absy[m].sum())
def ms_bin(Q, m):
    return (np.abs(Y-Q[:,:,4]).mean(1)/sc)[m].mean()
print('bin      n_all n_hold | CRPS% at.85 (all/hold) | best lam (all/hold) | mase% at .85 (all/hold) | n_top5 share of |dCRPS| ')
best_gain = {}
for i,nm in enumerate(names_f):
    m_all = ok&(bf==i); m_h = m_all&hold
    out=[]
    for m in (m_all,m_h):
        c0 = cr_bin(Qo,m); m0 = ms_bin(Qo,m)
        cs_ = np.array([cr_bin(Qo+lam*(Qe-Qo),m) for lam in lam_grid])
        ms_ = np.array([ms_bin(Qo+lam*(Qe-Qo),m) for lam in lam_grid])
        k85 = int(round(0.85*10))   # approx index 8 -> lam .8 ; use interpolation
        c85 = cr_bin(Qo+0.85*(Qe-Qo),m); mm85 = ms_bin(Qo+0.85*(Qe-Qo),m)
        out.append((100*(c85/c0-1), lam_grid[cs_.argmin()], 100*(cs_.min()/c0-1), 100*(mm85/m0-1), lam_grid[ms_.argmin()]))
    # influence: windows with largest |loss diff|
    dl = (qloss(Qe,Y).sum((1,2))-qloss(Qo,Y).sum((1,2)))[m_all]
    top = np.sort(np.abs(dl))[::-1][:5].sum()/np.abs(dl).sum()
    print(f"{nm:7s} {m_all.sum():5d} {m_h.sum():5d} | {out[0][0]:+6.1f}/{out[1][0]:+6.1f} | {out[0][1]:.1f}({out[0][2]:+.1f})/{out[1][1]:.1f}({out[1][2]:+.1f}) | {out[0][3]:+6.1f}/{out[1][3]:+6.1f} (mase-best lam {out[0][4]:.1f}/{out[1][4]:.1f}) | {top:.2f}")
```