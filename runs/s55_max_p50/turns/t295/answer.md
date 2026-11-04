The tails are benign. The 99th percentile of the 6-step shift is 2.7σ, there are only 24 windows beyond 3σ and they are net beneficial, and the worst single window costs 0.19% of total CRPS. On clean HOLD windows the paired differences are CRPS −17.6% (z = −14) and MASE −19.9% (about 0.9% relative standard error). I'm saving these findings to the notes file now, in case the kernel restarts again.

```python
add = """

## Progress (conversation 8)
- fwd_32 re-analysed offline (real paired forecasts v5 lam.85 vs original; L>=13 windows only = what exists at evaluation): all n=14149 CRPS -19.32% MASE -21.65%; CLEAN HOLD (md5>=750, never in any fit) n=3610: CRPS -17.60% (paired z=-14, se~1.2% rel) MASE -19.93% (se~.9% rel), better/worse windows 2324/1286; nonHOLD -19.92/-22.25 (in-sample gap ~2.3pt). Reweighted to origin-0 length mix (31% 13-20, 32% 21-32, 27% 33-48...): HOLD -15.45/-17.45, all -15.74/-18.73.
- real lam sweep (scaling realized shift, fan is rigid-translated): HOLD optimum lam .8-.9 CRPS (-16.1 reweighted at .85), MASE best .9; origin 6 alone also .85 => keep lam .85. By level tercile best lam .8/.8/1.0; by length bin chaotic (series clusters of equal length), oracle per-bin lam gain <0.5pt => L-gating dropped.
- median change along drift (sigma, 6 steps) by vol bins (low->high): orig +.67/+.64/+.18/-.21/-.45 ; v5 +1.10/+1.53/+1.30/+.94/+.34 ; actual +1.03/+1.44/+1.11/+.76/+.35 => original REVERSES drift in volatile series, v5 tracks actual in every bin.
- tails: realized |shift6| 99%=2.7 sigma, max 3.75; 24 windows >3 sigma, net beneficial; worst single window harm .19% of total CRPS; shift moves median toward actual in 78% windows.
- per-quantile best lam (CRPS): tau .1:.4 .2:.6 .3:.7 .5:.9 .7:1.1 .8:1.3 .9:1.5 => needs UP-skewed fan = up-drift asymmetry (odd) => not representable under flip averaging. |shift|-gated widening gains only ~-1.9% CRPS (same as global width) => NOT done (global-knob-like).
- Benchmark vs published M4 yearly (from memory): practice windows naive MASE 4.6-4.9 (published test 3.97) but Theta/Naive = .83-.84 (published .851), SES/Naive 1.00 => trend persistence at origins 6-12 ~ same as real test; practice windows are a fair proxy.
- ARCHITECTURE: median & mean come from POINT head; other quantiles = quantile_head_q - quantile_head_median + point_head_median; so fan = quantile head shape, median = point head.
- Installed /work/edited == cand_v5_l85 (v5 lam .85). Backups: best_4 (v4b), best_3 (v3b-1).
- PLAN: remaining passes (18 left at this point): probes (edge cases, synthetic families), real dose-response / ablations (x-part vs h-part, sign reversal) for causal evidence, then final.
"""
with open('/work/notes.md','a') as f: f.write(add)
print(len(open('/work/notes.md').read()))
```