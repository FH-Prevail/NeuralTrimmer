The benchmark answers the origin-0 question. On our practice windows Theta is 0.83–0.84 of Naive and SES is 1.00, against the published M4 yearly test values of 0.85 and about 1.00. So trend persistence at origins 6–12 is essentially the same as at the real evaluation point (our windows are, if anything, 1–2% more trend-friendly), and a strength of .85 is not tuned to an unrepresentative slice. 

Next I'm checking offline whether the fan around the shifted median has structure I haven't used. I look at the best strength for each quantile level separately, and at whether the optimal interval width depends on the size of the shift. A width term that depends on |shift| is an even function and survives flip-averaging, so it would be a series-specific effect rather than a global knob.

```python
okm = ok
hold_ok = ok & hold
def qloss_k(Q, m, k):
    f = Q[m][:,:,k]; y = Y[m]
    return (2*np.abs((y-f)*((y<=f).astype(float)-taus[k]))).sum()
print('best lam per quantile level (all L>=13 / HOLD), CRPS-share of level')
dQ = Qe-Qo
for k in range(9):
    res=[]
    for m in (okm, hold_ok):
        grid = np.arange(0.4,1.61,0.1)
        v = np.array([qloss_k(Qo+lam*dQ, m, k) for lam in grid])
        res.append((grid[v.argmin()], 100*(v.min()/qloss_k(Qo+0.85*dQ,m,k)-1)))
    print(f"tau={taus[k]:.1f} best lam all {res[0][0]:.1f} ({res[0][1]:+.2f}% vs .85)  hold {res[1][0]:.1f} ({res[1][1]:+.2f}%)")
# width scaling around edited median: global s0, and shift-gated s1
med_e6 = Qe[:,:,4]; shift_abs = np.abs(Qe[:,:,4]-Qo[:,:,4])/sdc[:,None]    # |shift| per h in sigma units
def crps_scaled(Qb, s0, s1, m):
    med = Qb[:,:,4:5]; fan = Qb - med
    sc_ = (s0 + s1*shift_abs)[:,:,None]
    return cr_bin(med + fan*sc_, m)
base_all = cr_bin(Qe, okm); base_h = cr_bin(Qe, hold_ok)
print('--- width scaling of edited fan: s = s0 + s1*|shift|/sd ; CRPS change vs edited (%), all / HOLD')
for s0 in [1.0,1.1,1.2,1.3,1.4]:
    row=[]
    for s1 in [0.0,0.1,0.2,0.3,0.5]:
        row.append(f"s1={s1}: {100*(crps_scaled(Qe,s0,s1,okm)/base_all-1):+.2f}/{100*(crps_scaled(Qe,s0,s1,hold_ok)/base_h-1):+.2f}")
    print(f"s0={s0}", ' | '.join(row))
print('mean |shift|/sd by h:', np.round(np.nanmean(shift_abs[okm],0),3), ' median', np.round(np.median(shift_abs[okm],0),3))
```