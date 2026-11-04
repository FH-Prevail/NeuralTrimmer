The procedure details are confirmed. The median comes from the point head, and the fan is the quantile head's shape relative to its own median. The flip average cancels any odd-symmetric bias, so the up-drift asymmetry cannot be recovered by any weight edit. 

Next I'm checking for catastrophic cases and tails: the distribution of the realized 6-step shift in sigma units, and the worst windows by CRPS increase, to see whether they share an identifiable failure class (structural breaks, spikes, extreme drift). I use the HOLD subset for the readout.

```python
sh6 = (Qe[:,5,4]-Qo[:,5,4])/sdc
print('shift h=6 (sigma): quantiles 1,5,25,50,75,95,99, max abs:', np.round(np.quantile(sh6[ok],[.01,.05,.25,.5,.75,.95,.99]),2), round(float(np.abs(sh6[ok]).max()),2))
lo_w = qloss(Qo,Y).sum((1,2)); le_w = qloss(Qe,Y).sum((1,2))
dl = (le_w-lo_w)
tot = lo_w[ok].sum()
idx = np.where(ok)[0]; worst = idx[np.argsort(dl[idx])[::-1][:12]]
print('total CRPS-num (orig, L>=13):', tot, ' sum of positive diffs:', dl[idx][dl[idx]>0].sum()/tot, ' sum of negative diffs:', dl[idx][dl[idx]<0].sum()/tot)
print('worst windows: item origin L  dCRPSnum/tot  shift6  chg_y6(sigma from last)  vol  dall  |y|mean')
for i in worst:
    print(ids[i], org[i], L[i], f"{dl[i]/tot:+.4f}", f"{sh6[i]:+.2f}", f"{chg_y[i]:+.2f}", f"{vol[i]:.3f}", f"{dall[i]:+.3f}", f"{lvl_abs[i]:.0f}", cat[i])
# fraction of total harm from windows with |shift|>3 sigma
big = np.abs(sh6)>3
print('windows with |shift6|>3 sigma: n', (big&ok).sum(), ' share of positive dCRPS from them', dl[big&ok][dl[big&ok]>0].sum()/dl[idx][dl[idx]>0].sum(), ' their net dCRPS/tot', dl[big&ok].sum()/tot)
# bad-direction analysis: windows where shift sign disagrees with actual change sign
agree = np.sign(sh6)==np.sign(chg_y-chg_o)
print('share of windows where edit moved median toward the actual (sign of shift == sign of needed move):', agree[ok].mean())
# paired se of CRPS diff on HOLD via delta method (ratio of sums)
m = hold_ok
a = le_w[m]/9; b = lo_w[m]/9; w_ = absy[m]; R1 = a.sum()/w_.sum(); R0 = b.sum()/w_.sum()
d_i = (a - b) - (R1-R0)*w_     # linearised residual of difference
se = np.sqrt((d_i**2).sum())/w_.sum()
print(f"HOLD paired CRPS diff {R1-R0:+.5f} (se {se:.5f}) rel {100*(R1/R0-1):+.2f}% ; z={(R1-R0)/se:.1f}")
dm = (np.abs(Y-Qe[:,:,4]).mean(1)-np.abs(Y-Qo[:,:,4]).mean(1))[m]/sc[m]
print(f"HOLD paired MASE diff {dm.mean():+.4f} (se {dm.std(ddof=1)/np.sqrt(m.sum()):.4f}) rel {100*dm.mean()/(np.abs(Y-Qo[:,:,4]).mean(1)/sc)[m].mean():+.2f}% ; better/worse windows {(dm<0).sum()}/{(dm>0).sum()}")
```