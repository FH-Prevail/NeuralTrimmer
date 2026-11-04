The per-bin picture is bumpy (−24% at 33–36 but −6% at 41–44 for all windows and −13% on HOLD). That looks like clusters of M4 series with identical lengths rather than a clean length effect. The oracle gain from per-bin strength is under 0.5 pts, so I'm dropping the idea of gating by context length. Next I'm checking whether the optimal strength depends on series scale or volatility. The CRPS weights windows by |y|, so if large-scale windows prefer a different strength, weighting the fit would matter. I'll also tabulate the fraction of whole-context drift that each model extrapolates, by volatility bin, for the final report.

```python
hist = {r.item_id: r.history for r in PRACTICE.itertuples()}
def ctx_feats(i):
    h = hist[ids[i]]; c = np.asarray(h[:len(h)-org[i]], float)
    sd = c.std() if c.std()>0 else 1.0
    u = (c-c.mean())/sd
    d = np.diff(u)
    return c.mean(), sd, (u[-1]-u[0])/(len(u)-1), d.std(), np.abs(d).mean()
F = np.array([ctx_feats(i) for i in range(len(ids))])
lvl, sdc, dall, vol, mad = F.T
lvl_abs = np.abs(Y).mean(1)
fo = lambda Q: (Q[:,5,4]-Q[:,5,4]*0)  # placeholder
last = np.array([hist[ids[i]][len(hist[ids[i]])-org[i]-1] for i in range(len(ids))], float)
# 6-step median change from last value, in sigma units
chg_o = (Qo[:,5,4]-last)/sdc; chg_e = (Qe[:,5,4]-last)/sdc; chg_y = (Y[:,5]-last)/sdc
def tercile_report(var, name, mask, nb=3):
    qs = np.quantile(var[mask], np.linspace(0,1,nb+1)); b = np.clip(np.digitize(var, qs[1:-1]),0,nb-1)
    print(name, 'edges', np.round(qs,3))
    for k in range(nb):
        m = mask&(b==k); c0=cr_bin(Qo,m); m0=ms_bin(Qo,m)
        cs_ = np.array([cr_bin(Qo+lam*(Qe-Qo),m) for lam in lam_grid]); 
        print(f"  bin{k} n={m.sum():5d} CRPS% at.85 {100*(cr_bin(Qo+.85*(Qe-Qo),m)/c0-1):+6.1f} best lam {lam_grid[cs_.argmin()]:.1f} ({100*(cs_.min()/c0-1):+.1f})  MASE% at .85 {100*(ms_bin(Qo+.85*(Qe-Qo),m)/m0-1):+6.1f}")
tercile_report(np.log(lvl_abs+1e-9), 'level (log mean|y|)', ok)
tercile_report(vol, 'volatility std(diff u)', ok, 5)
print('--- fraction of whole-context drift (6*dall) extrapolated by median 6-step change, by volatility bin (L>=13)')
qs = np.quantile(vol[ok], np.linspace(0,1,6)); b = np.clip(np.digitize(vol, qs[1:-1]),0,4)
for k in range(5):
    m = ok&(b==k)&(np.abs(dall)>0.02)
    den = (6*dall[m]); sgn = np.sign(dall[m])
    fr = lambda c: np.median(c[m]*sgn)/np.median(np.abs(den))
    print(f"vol {qs[k]:.3f}-{qs[k+1]:.3f} n={m.sum():5d}  orig {np.median(chg_o[m]*sgn):+.2f}  v5 {np.median(chg_e[m]*sgn):+.2f}  actual {np.median(chg_y[m]*sgn):+.2f}  (units: sigma, signed along drift; |6*dall| median {np.median(np.abs(den)):.2f})")
```