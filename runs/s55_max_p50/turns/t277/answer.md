The saturation is the same for both decoders: the realized shift per designed unit falls from about 1.2 at small shifts to 0.86 at 3-5σ. This comes from the post-FF RMSNorm, because the added vector is comparable in size to the MLP's own output. The two decoders are very similar (S-correlation 0.95). The simulator assumes a linear response, so it should not be trusted for fine decisions, and the real optimum strength needs to be measured on real forecasts. I'll do a dose-response on v5's real forecasts, scaling the realized shift of each window by λ', overall and in bins of designed |S|. This shows the effective real optimum strength and what response curve would be ideal.

```python
# Dose-response on REAL v5 forecasts: q = q_orig + lam'*(q_edit - q_orig), overall (HOLD and all) and by designed |S| bins.
qo_r = O32['q'].astype(np.float64)[cm2]; qe_r = E32['q'].astype(np.float64)[cm2]
def ev_scaled(lamp, mk):
    qq = qo_r[mk] + lamp*(qe_r[mk]-qo_r[mk]); yy=y2[mk]; sc=sc2[mk]
    l1 = ql(qq,yy); m1 = mase_w(qq,yy,sc); l0_=ql(qo_r[mk],yy); m0_=mase_w(qo_r[mk],yy,sc)
    return 100*(l1.sum()/l0_.sum()-1), 100*(m1.mean()/m0_.mean()-1)
mk_all = np.ones(len(j2),bool); mk_hold = md2>=750
print('lam\' | ALL crps/mase | HOLD crps/mase')
for lp in (0.6,0.7,0.8,0.9,1.0,1.1,1.2):
    print(lp, tuple(np.round(ev_scaled(lp,mk_all),2)), tuple(np.round(ev_scaled(lp,mk_hold),2)))
absS = np.abs(S5_6)
print('by designed |S| bin (ALL): n | crps% at lam\' .7 .85 1.0 1.15 1.3 | best lam\'')
for lo__,hi__ in ((0,0.5),(0.5,1),(1,1.5),(1.5,2),(2,5)):
    b = (absS>=lo__)&(absS<hi__)
    vals = [ev_scaled(lp,b)[0] for lp in (0.7,0.85,1.0,1.15,1.3)]
    grid = np.arange(0.4,1.81,0.1); curve=[ev_scaled(lp,b)[0] for lp in grid]
    print(f' [{lo__},{hi__}) n={b.sum():5d}', np.round(vals,2), ' best', round(grid[int(np.argmin(curve))],1))
```