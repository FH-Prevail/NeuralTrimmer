Honest result on the untouched hold-out items (6,076 windows, never used in any fit), in the validated simulator:

| Decoder | Strength | CRPS | MASE |
|---|---|---|---|
| v4b | 1.0 | -17.25% | -19.45% |
| v5 | 0.85 | -18.76% | -20.70% |

With the evaluation context-length mix, v5 at 0.85 gives -17.46% CRPS and -19.27% MASE, against -16.44% and -18.54% for v4b, so it is about 1.0 point better on CRPS. The edit builder reproduces v4b exactly (zero difference), so v5 can be built with the same construction at the calibrated strength 0.85. I'll build it, install it, keep a copy, and record the findings in the notes. Then I'll test it for real on the same 18,000 windows as fwd_26 (sample 9000, seed 1, origins 6 and 7), which allows a paired comparison against v4b on the hold-out items.

```python
# Build v5 (lam .85) via builder, install as /work/edited, backup copy, update notes.
lam_edit = 0.85
rho_v5 = lam_edit*beta_v5[:1280].astype(np.float64); bf_v5 = lam_edit*beta_v5[1280:].astype(np.float64)
e0v5, e1v5 = build_edit(rho_v5, bf_v5)
save_edit('stacked_xf.19.ff0.weight', torch.from_numpy(e0v5)); save_edit('stacked_xf.19.ff1.weight', torch.from_numpy(e1v5))
if os.path.exists('/work/cand_v5_l85'): shutil.rmtree('/work/cand_v5_l85')
shutil.copytree('/work/edited','/work/cand_v5_l85')
np.savez('/work/ingredients_v5.npz', rho_x=rho_v5, beta_full=bf_v5, lam=lam_edit, nu=0.03, K=K, rms_ref=rms_ref, beta_unscaled=beta_v5)
print('edited:', edited(), ' ff0 row984 norm', np.linalg.norm(load('stacked_xf.19.ff0.weight')[984].numpy()), ' v4b rho norm', np.linalg.norm(I4['rho_x']))
open('/work/notes.md','a').write("""- SIM REBUILT & VALIDATED (conv 7): realized shift_h (sigma) = slope_h*T_old, T_old=rms_ref*0.5*(p0/ro0-p1/ro1), p=X@beta_mix, ro=rms(ff1_orig@h) per pass; slopes [.103,.234,.382,.548,.689,.83] (profile pi=[.124,.282,.46,.66,.83,1] x .83); fwd_26 common 12339 windows: real v4b -18.99/-20.98, sim -18.70/-20.80. K=.83/(mult/conv)=.7461: for decode z=X@beta_edit realized 6-step shift S=K*rms_ref*0.5*(z0/ro0-z1/ro1).
- exact features reconstructed (cols30 = 15 base + 15 products; curv6=6*(slope6(u[-6:])-slope6(u[-12:-6]))); oracle (ridge on 30 feats vs clipped s*) R2 only .26; oracle sim on VAL -17.2 (lam .8).
- DECODER v5: stacked ridge (rows: pass x target +S*ro/(K*rms_ref), pass -x target -S*ro/(...)), target s* = LS rigid shift on profile pi of (Y-med)/sd, clipped p5/p95 (-1.22,4.69), nu=.03 rel to mean diag(G), origin weights 1/.5/.25 (origins 6-7/8-9/10+), a=1 (pure label) beats mix a=.5 now (21.6k windows: VAL sim -18.11/-20.15 vs -17.7/-19.9). learning curve (n windows 5.4k/10.8k/16.2k/21.6k): -16.6/-17.6/-18.0/-18.1 (flattening). clip p1/99 same, tighter worse; length-reweighted fit worse; origins 6-7-only slightly worse. Optimum strength lam ~.85 (sharp: lam 1.0 -17.3, 1.2 -14.4 => over-shift costly).
- HOLD (md5>=750, n=6076, origins 6-7, untouched by any fit): sim v4b -17.25/-19.45 (mix -16.44/-18.54); v5 (fit on md5<750, 31060 windows) lam .85: -18.76/-20.70 (mix -17.46/-19.27). => v5 ~1.0-1.5 pts better CRPS in sim.
- build_edit(rho_x,beta_full) re-implemented (om=ingredients_v3.omega_unit, f=.18939, pair 984/316, rank-1 on other cols of ff1 with bf[pair]=0) reproduces v4b exactly (diff 0.0). v5 lam .85 saved /work/cand_v5_l85, installed in /work/edited. best_4 = v4b (backup).
""")
```