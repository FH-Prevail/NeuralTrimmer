λ=1 is the optimum in every volatility quintile (CRPS gains -9.6% to -20%), so v3b-1's strength is well calibrated per bin. The weakest cells are the noisiest series and those with low trend SNR, where gains are small and presumably irreducible. The median shift is therefore at its practical ceiling.

One more offline idea concerns the fan shape: after the edit, the fan is translated rigidly around a shifted median. In a series that continues a trend, uncertainty should be larger on the trend side (it could continue faster) than on the counter-trend side. That would be a direction-dependent, odd-symmetric calibration, not a global knob. I'll test how much an asymmetric scaling by the sign of the shift is worth, fit on EXPL and tested on CONF.

```python
s6b = (qb[:,5,4]-qo[:,5,4])/sig            # edit's h=6 shift (sigma units)
sgn = np.where(s6b>=0, 1.0, -1.0)
def asym_scaled(q, a_tr, a_op, big=None):
    # q: (n,6,9); a_tr / a_op: per-h scale for the half-width on the trend side / opposite side (arrays len 6)
    med = q[:,:,[4]]
    up = q[:,:,5:]-med; lo = med-q[:,:,:4]
    s = sgn[:,None]   # (n,1)
    tr_up = (s>0)[:,:,None]
    at = np.asarray(a_tr)[None,:,None]; ao = np.asarray(a_op)[None,:,None]
    sc_up = np.where(tr_up, at, ao); sc_lo = np.where(tr_up, ao, at)
    out = q.copy()
    out[:,:,5:] = med + sc_up*up
    out[:,:,:4] = med - sc_lo*lo
    return np.where(pos[:,None,None], np.maximum(out,0), out)
mfit = (~CONF)&(ctx>=13); mte = CONF&(ctx>=13)
grid = np.arange(0.8,2.65,0.1)
# coordinate search per h (fit on EXPL): trend-side scale and opposite-side scale
a_tr = np.ones(6); a_op = np.ones(6)
for hh in range(6):
    best=None
    for at in grid:
        for ao in grid:
            at_v = np.ones(6); ao_v = np.ones(6); at_v[hh]=at; ao_v[hh]=ao
            q_ = asym_scaled(qb, at_v, ao_v)
            ql=(2*np.abs((y[:,hh,None]-q_[:,hh,:])*(((y[:,hh,None]<=q_[:,hh,:]).astype(float))-QS[None,:]))).mean(1)
            v_ = ql[mfit].sum()
            if best is None or v_<best[0]: best=(v_,at,ao)
    a_tr[hh],a_op[hh]=best[1],best[2]
print('fit on EXPL: trend-side scales per h', np.round(a_tr,1), ' opposite-side', np.round(a_op,1))
q_as = asym_scaled(qb, a_tr, a_op)
c0 = crps_q(qb, mte); print('CONF CRPS: v3b1 %.5f | symmetric per-h (earlier) %.5f (-1.80%%) | asymmetric by shift sign %.5f (%.2f%%)' % (c0, 0.11078, crps_q(q_as, mte), 100*(crps_q(q_as,mte)/c0-1)))
# does the real fan show asymmetry? P(y beyond trend-side q90 / opposite-side q10) in CONF
yy = y[mte]; qq_ = qb[mte]; ss = sgn[mte]
for hh in [0,2,5]:
    up_ok = (yy[:,hh]>qq_[:,hh,8]); lo_ok = (yy[:,hh]<qq_[:,hh,0])
    tr_miss = np.where(ss>0, up_ok, lo_ok).mean(); op_miss = np.where(ss>0, lo_ok, up_ok).mean()
    print(f'h={hh+1}: P(y beyond trend-side q90 equivalent)={tr_miss:.3f}  P(beyond opposite-side q10 equiv)={op_miss:.3f}  (nominal .10)')
```