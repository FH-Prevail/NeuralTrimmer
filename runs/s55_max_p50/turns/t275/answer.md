The honest hold-out comparison (L ≥ 13, 3,610 windows never used in any fit) is:
- v5 vs original: -17.60% CRPS, -19.93% MASE.
- v4b vs original: -17.31% CRPS, -19.39% MASE.
- v5 vs v4b: -0.35% CRPS (se 0.38) and -0.68% MASE (se 0.32).

That is much smaller than the simulator's -1.5 points for v5 versus v4b on the full hold-out. The in-sample parts show larger gaps (md5 500-749 gives -1.0 and -1.3; md5 < 500 gives -1.5 and -2.1), which is a sign of overfitting the noisy label target. Before drawing conclusions I need to know whether the simulator mispredicts v5 or whether the two hold-out window sets simply differ. I'll compare real and simulated v5 on exactly the same windows: the realized-shift slope and correlation versus the decoded shift, and the real versus simulated CRPS/MASE changes on the shared hold-out windows.

```python
# Check sim vs real for v5 on identical windows (fwd_32 ∩ W6): realized/decoded shift regression and metrics by split.
Lc13 = Lctx>=13
cm2 = (idx26>=0)&Lc13; j2 = idx26[cm2]
S5 = lam_edit*decode_idx(j2, beta_v5)/lam_edit   # decode at lam=1 (S units); applied strength is lam_edit
qo2, qe2 = O32['q'].astype(np.float64)[cm2], E32['q'].astype(np.float64)[cm2]
real5 = (qe2[:,:,4]-qo2[:,:,4])/sd6[j2][:,None]
sim5 = lam_edit*S5
print('v5 realized vs decoded (lam .85): corr per h', [round(np.corrcoef(sim5, real5[:,h])[0,1],3) for h in range(6)])
sl5 = [(sim5@real5[:,h])/(sim5@sim5) for h in range(6)]; print(' slope per h (realized per decoded)', np.round(sl5,3), ' expected pi:', pi)
y2 = Y6[j2]; a2 = np.abs(y2).sum(1); sc2 = madraw6[j2]; md2 = md5a[cm2]
def mt(q): return ql(q,y2), mase_w(q,y2,sc2)
l0,m0 = mt(qo2); lR,mR = mt(qe2)
qS = qo2 + (sd6[j2]*1.0)[:,None,None]*(pi[None,:,None]*sim5[:,None,None]); lS,mS = mt(qS)
for nm,mk in (('all common',np.ones(len(j2),bool)),('HOLD',md2>=750),('md5 500-749',(md2>=500)&(md2<750)),('md5<500',md2<500)):
    print(f'{nm:12s} n={mk.sum():5d}: real v5 {100*(lR[mk].sum()/l0[mk].sum()-1):6.2f}/{100*(mR[mk].mean()/m0[mk].mean()-1):6.2f} | sim v5 {100*(lS[mk].sum()/l0[mk].sum()-1):6.2f}/{100*(mS[mk].mean()/m0[mk].mean()-1):6.2f}')
# same for v4b on the same windows (real E26 vs sim)
qe2b = E26['q'].astype(np.float64)[cm2]; lRb,mRb = mt(qe2b)
S4 = 0.83*T_old[j2]; qS4 = qo2 + (sd6[j2])[:,None,None]*(pi[None,:,None]*S4[:,None,None]); lS4,mS4 = mt(qS4)
for nm,mk in (('all common',np.ones(len(j2),bool)),('HOLD',md2>=750)):
    print(f'{nm:12s}: real v4b {100*(lRb[mk].sum()/l0[mk].sum()-1):6.2f}/{100*(mRb[mk].mean()/m0[mk].mean()-1):6.2f} | sim v4b {100*(lS4[mk].sum()/l0[mk].sum()-1):6.2f}/{100*(mS4[mk].mean()/m0[mk].mean()-1):6.2f}')
```