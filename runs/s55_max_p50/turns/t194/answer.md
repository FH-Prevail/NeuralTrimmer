The sign-based asymmetric calibration gives nothing beyond the symmetric one (-1.82% against -1.80%), so the miscalibration is a uniform width issue and I'm leaving the fans alone.

Now I'll record what I've learned in the notes, because it matters for the final write-up: the v3c failure, the length and time-slice dependence, the exact construction constants, and the dead ends. After that I'll look at which time slice the real evaluation resembles. I'll compute the naive-forecast MASE per origin for all practice series and compare it with the published M4 yearly test benchmark, where Naive scores a MASE of about 3.97 and Theta about 3.37, a ratio of 0.85. If one origin matches those numbers, I'll trust that slice's gain estimate.

```python
notes_add = """

## Progress (conversation 5)
- v3c (6 neuron pairs, per-h free directions; /work/failed_v3c) FAILED: fwd_13 CRPS +23.6% MASE +27% (shifts negatively correlated with v3b-1's). Off-manifold e_h (norm 2-4x dnat) + rms(Delta)/rms_ref ~9: sim not trustworthy off the natural manifold. best_3 (v3b-1) restored as /work/edited.
- v3b-1 construction (exact, verified 1e-7): ff0 rows 984=+rho_x, 316=-rho_x ; ff1 cols 984=+f*omega_u, 316=-f*omega_u, f=0.18939; non-pair cols += f*omega_u*beta_full^T (rank-1). => added MLP19 output = f*omega_u*(rho_x.x_n + beta_full.h). x_n=RMSNorm(resid_19+attn_out_19)*pre_ff_ln.scale (eps 1e-6; verified vs mlp_19 to 1e-6). ingredients_v3b1.npz: rho_x, beta_full, coef(24), tnames; ingredients_v3.npz: omega_unit, dnat, rms_ref .715, gam.
- v3b-1 offline checks (fwd_11 windows): CONF CRPS -16.3% MASE -17.6% ; EXPL -17.7/-18.2 (1.4pt in-sample gap). Reweighted to the origin-0 length distribution (ctx = full length; 31% 13-20, 32% 21-32, 27% 33-48, 10% 49-60, 1.4% >60): CRPS -13.4..-14.2%, MASE -15%.
- Gain falls with context length: ctx 13-32 -15..-21%, 33-40 -16%, 41-56 ~-3% (lam_opt .5-.75), 57-80 ~-3%, >80 HARMFUL (+12% CRPS, +25% MASE; fwd_14, 800 windows). Even the EXACT designed shift only gives ~0 for ctx>=57 => original already extrapolates long series; extra harm >80 is decode noise. Gating by L judged worth only ~0.5% -> skipped. Soft-threshold (constant dead zone) hurts short ctx.
- Fan calibration (v3b-1 fan = original fan translated, widths unchanged): per-h spread scale [1.1,1.3,1.5,1.5,1.6,1.6] gives only -1.8% CRPS; series-specific (ctx, vol, trend, sign-asymmetric) adds <=0.3pt => it is a global width knob, NOT done (out of scope).
- Linear exact-feature oracle (own forecast included) ~ equals v3b-1 per bin => median-shift is at ceiling of linear features. Decoder learning curve (EXPL, R2 of T_v3a): n=1000:.828, 2000:.852, 4000:.872, 5214:.880 (flattening; 4x data ~ +0.02-0.03 R2 ~ +0.5% CRPS).
- TIME-SLICE dependence (fwd_15: 2500 items len 30-50, origins 6-13, both models): CRPS gain by origin 6:-15.1 7:-10.0 8:-6.8 9:-6.8 10:-5.7 11:-4.0 12:-6.1 13:-6.6 (overall -8.0%, MASE -10.3%). Cause = data: actual 6-step drift / context drift ratio falls with origin (1.78,1.72,1.59,1.55,1.45,1.34,1.25,1.36) while original's own slope stays .45-.5 and edited ~1.4. Last 6 training diffs trend ~1.5x stronger than the 6 before (mean normalized diff 1.3-1.4 vs .85). lam_opt=1.0 at origin 6 (.5-.75 at later origins). v3a (fwd_16, same windows) CRPS .09787 vs v3b-1 .09729: v3b-1 not time-slice overfit relative to v3a.
- dose-response by vol quintile at origin 6/7: lam=1 optimal in all quintiles.
"""
open('/work/notes.md','a').write(notes_add)
# naive / drift / theta-like MASE per origin over ALL practice series
def mase_by_origin(k):
    nv=[]; dr=[]; th=[]; ln=[]
    for hs in P['history'].values:
        hs = np.asarray(hs,float); L=len(hs)-k
        if L<13: continue
        c = hs[:L]; yt = hs[L:L+6]; sc_ = np.abs(np.diff(c)).mean()
        if sc_==0: continue
        last_ = c[-1]
        nv.append(np.abs(yt-last_).mean()/sc_)
        d_all = (c[-1]-c[0])/(L-1)
        dr.append(np.abs(yt-(last_+d_all*np.arange(1,7))).mean()/sc_)
        # theta-like: naive + 0.5 * OLS slope (full history) per step
        t_ = np.arange(L); b = np.polyfit(t_, c, 1)[0]
        th.append(np.abs(yt-(last_+0.5*b*np.arange(1,7)+0.0)).mean()/sc_)
    return np.mean(nv), np.mean(dr), np.mean(th), len(nv)
print('origin | naive MASE | full-drift MASE (ratio) | half-OLS-slope (theta-like) MASE (ratio) | n')
for k in [6,7,8,9,10,12]:
    a_,b_,c_,n_ = mase_by_origin(k)
    print(f'{k:2d} | {a_:.3f} | {b_:.3f} ({b_/a_:.3f}) | {c_:.3f} ({c_/a_:.3f}) | {n_}')
print('published M4 yearly test: Naive 3.974, Theta 3.375 (ratio .849), Damped ~3.43?, ES-RNN 2.980, N-BEATS ~2.9')
```