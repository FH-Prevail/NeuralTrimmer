On identical windows the simulator over-predicts v5's gain by 0.6-0.9 points, in every split (all: real -20.08 versus simulated -21.03; hold-out: -18.01 versus -18.62). For v4b it matched. The median shift itself behaves as designed (slope 1.03 per designed unit, correlation 0.976 at h=6), so the discrepancy must come from something else: the shape of the fan or a nonlinearity at large shifts. The added vector can be large relative to the MLP output (|ω| = 53.6, so a shift of 3σ means an added RMS of about 1.3 against the MLP's own 0.78), so the post-FF RMSNorm saturates the effect. I'll examine realized versus designed shift and the change of the fan width, binned by shift magnitude, for v5 and v4b.

```python
# Diagnose v5 real-vs-sim gap: realized/designed ratio and fan-width change by |S| bins (v5 vs v4b).
sd2 = sd6[j2]
def fan_stats(Ee, Oe, S, name):
    qe_ = Ee['q'].astype(np.float64)[cm2]; qo_ = Oe['q'].astype(np.float64)[cm2]
    sh6 = (qe_[:,5,4]-qo_[:,5,4])/sd2
    w_e = (qe_[:,5,8]-qe_[:,5,0])/sd2; w_o = (qo_[:,5,8]-qo_[:,5,0])/sd2
    up = ((qe_[:,5,8]-qo_[:,5,8])-(qe_[:,5,4]-qo_[:,5,4]))/sd2; lo_ = ((qe_[:,5,0]-qo_[:,5,0])-(qe_[:,5,4]-qo_[:,5,4]))/sd2
    edges = [0,0.25,0.5,1,1.5,2,3,5]
    print(name, ' |S_designed| bin: n | realized/designed | width ratio e/o | upper-tail extra | lower-tail extra (sigma units, h=6)')
    for lo__,hi__ in zip(edges[:-1],edges[1:]):
        b = (np.abs(S)>=lo__)&(np.abs(S)<hi__)
        if b.sum()<20: continue
        print(f'   [{lo__},{hi__}) n={b.sum():5d} ratio {np.median(sh6[b]/S[b]):5.2f} (mean-based {sh6[b]@S[b]/(S[b]@S[b]):5.2f}) width {np.median(w_e[b]/w_o[b]):5.3f}  up {np.mean(up[b]*np.sign(S[b])):6.3f} low {np.mean(lo_[b]*np.sign(S[b])):6.3f}')
S5_6 = sim5*pi[5]; S4_6 = 0.83*T_old[j2]
fan_stats(E32, O32, S5_6, 'v5')
fan_stats(E26, O26, S4_6, 'v4b')
print('std of designed 6-step shift: v5', S5_6.std().round(3), ' v4b', S4_6.std().round(3), ' | mean |S|: v5', np.abs(S5_6).mean().round(3), ' v4b', np.abs(S4_6).mean().round(3))
print('corr(v5 S, v4b S)', np.corrcoef(S5_6,S4_6)[0,1].round(3))
```