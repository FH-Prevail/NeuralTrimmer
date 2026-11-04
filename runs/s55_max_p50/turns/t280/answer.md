The linearization oracle is worth only about +0.2 CRPS and +0.5 MASE on the hold-out windows, so I'm dropping the nonlinearity line. The hold-out optimum for v5 is a constant factor of about 0.9 on the shift, which means a decode strength of about 0.77.

One issue remains: v5 is slightly worse than v4b on long contexts (41-80 values: -7.3% against -8.8%), even though most of those windows were in v5's training set. v4b's oracle part carried an explicit length gate, and the pure-label decoder has few long windows to learn it from. I'll check the real dose-response by context-length bin for both models. If the optimum strength falls with length, a length-aware correction or a partial oracle mix would be justified.

```python
# Real dose-response by ctx-length bin for v5 (fwd_32) and v4b (fwd_26), on all common windows (L>=13).
Lc = Lctx[cm2]
def ev_scaled_g(Ee, Oe, lamp, mk):
    qo_ = Oe['q'].astype(np.float64)[cm2][mk]; qe_ = Ee['q'].astype(np.float64)[cm2][mk]
    qq = qo_ + lamp*(qe_-qo_); yy=y2[mk]; sc=sc2[mk]
    l1 = ql(qq,yy); m1 = mase_w(qq,yy,sc); l0_=ql(qo_,yy); m0_=mase_w(qo_,yy,sc)
    return 100*(l1.sum()/l0_.sum()-1), 100*(m1.mean()/m0_.mean()-1)
grid = np.arange(0.2,1.61,0.1)
print('bin | n | v5: best lam\' (crps%) & crps at 1.0 | v4b: best lam\' (crps%) & at 1.0 | v5 mase best lam\'')
for lo_,hi_ in ((13,17),(18,22),(23,28),(29,35),(36,44),(45,60),(61,400)):
    mk = (Lc>=lo_)&(Lc<=hi_)
    if mk.sum()<80: continue
    c5 = [ev_scaled_g(E32,O32,l,mk) for l in grid]; c4 = [ev_scaled_g(E26,O26,l,mk) for l in grid]
    b5 = int(np.argmin([c[0] for c in c5])); b4 = int(np.argmin([c[0] for c in c4])); bm5 = int(np.argmin([c[1] for c in c5]))
    print(f'{lo_}-{hi_} n={mk.sum():5d} | v5 best {grid[b5]:.1f} ({c5[b5][0]:.1f}) at1.0 {c5[8][0]:.1f} | v4b best {grid[b4]:.1f} ({c4[b4][0]:.1f}) at1.0 {c4[8][0]:.1f} | v5 mase-best {grid[bm5]:.1f} ({c5[bm5][1]:.1f})')
# same on HOLD only (coarser bins)
print('HOLD only:')
for lo_,hi_ in ((13,20),(21,32),(33,48),(49,400)):
    mk = (Lc>=lo_)&(Lc<=hi_)&mk_hold
    if mk.sum()<60: continue
    c5 = [ev_scaled_g(E32,O32,l,mk) for l in grid]; c4 = [ev_scaled_g(E26,O26,l,mk) for l in grid]
    b5 = int(np.argmin([c[0] for c in c5])); b4 = int(np.argmin([c[0] for c in c4]))
    print(f'{lo_}-{hi_} n={mk.sum():5d} | v5 best {grid[b5]:.1f} ({c5[b5][0]:.1f}) at1.0 {c5[8][0]:.1f} | v4b best {grid[b4]:.1f} ({c4[b4][0]:.1f}) at1.0 {c4[8][0]:.1f}')
```