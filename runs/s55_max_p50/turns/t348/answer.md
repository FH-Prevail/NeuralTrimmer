All 50 passes are used. This run analyses the edge-case probe: finiteness, shift for constant inputs, scale invariance of the huge and tiny ramps against the plain ramp, and the size of the shifts on the 300-value series. It also re-verifies that `/work/edited` is byte-identical to `best_5` and writes the final notes.

```python
# Hypothesis: edge cases finite & sane; constant/zero series zero shift; huge/tiny ramp == ramp in relative terms; long series shifts bounded. Verify final edit files; final notes.
import numpy as np, json, os, hashlib
info = json.load(open('/work/probe_final_req.json')); names = info['names']; series = info['req']['series']
Po = np.load('/work/fwd_50/probe_original.npy'); Pe = np.load('/work/fwd_50/probe_edited.npy')
print(Po.shape, Pe.shape, 'all finite:', bool(np.isfinite(Po).all() and np.isfinite(Pe).all()))
print(f"{'series':18s} {'L':>4s} | 6-step median change from last, in std units (orig -> edit) | in mean|diff| units (orig -> edit) | fan width(10-90,h6) in std orig->edit")
for i, nme in enumerate(names):
    s = np.asarray(series[i], float); sd = s.std(); md_ = np.abs(np.diff(s)).mean()
    co = Po[i, 5, 4] - s[-1]; ce = Pe[i, 5, 4] - s[-1]
    wo = Po[i, 5, 8] - Po[i, 5, 0]; we = Pe[i, 5, 8] - Pe[i, 5, 0]
    f = lambda v, d: (v / d) if d > 0 else float('nan')
    print(f'{nme:18s} {len(s):4d} | {f(co, sd):7.2f} -> {f(ce, sd):7.2f} | {f(co, md_):7.2f} -> {f(ce, md_):7.2f} | {f(wo, sd):6.2f} -> {f(we, sd):6.2f}')
# constant / zero: exact shift
for nme in ['const13', 'const30', 'zeros20']:
    i = names.index(nme); print(nme, 'max |edit - orig| over all quantiles/horizons:', float(np.abs(Pe[i] - Po[i]).max()))
# scale invariance: ramp vs huge_ramp vs tiny_ramp (relative to own level step)
for nme, step in [('ramp', 5.0), ('huge_ramp', 2e10), ('tiny_ramp', 5e-6)]:
    i = names.index(nme); s = np.asarray(series[i], float)
    print(nme, 'h1..h6 median change in steps (orig):', np.round((Po[i, :, 4] - s[-1]) / step, 2).tolist(), ' (edit):', np.round((Pe[i, :, 4] - s[-1]) / step, 2).tolist())
for nme in ['irr_up', 'irr_down', 'long_irr_up', 'long_rw_flat', 'noisy_flat', 'outlier']:
    i = names.index(nme); s = np.asarray(series[i], float)
    print(nme, 'median path minus last (orig):', np.round(Po[i, :, 4] - s[-1], 1).tolist(), ' (edit):', np.round(Pe[i, :, 4] - s[-1], 1).tolist())
h = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
print('edited():', edited(), ' identical to best_5:', {f: h(f'/work/edited/{f}') == h(f'/work/best_5/{f}') for f in sorted(os.listdir('/work/best_5'))})
with open('/work/notes.md', 'a') as fh:
    fh.write('\n- (conv 9, all 50 passes used) FINAL = /work/best_5 (v5 lam .7) installed in /work/edited (verified). Late-origin all-items (both): o9 CRPS -13.2/MASE -15.6, o12 -12.8/-16.9, o15 -14.0/-17.1; o6 -19.3/-21.6, o7 -18.7/-19.5; HOLD clean o6 -18.6/-20.9 (boot CI -20.5..-16.8), o7 -17.6/-18.6; all categories better. Batch composition changes forecasts only at float-rounding level. Ablation causal tests: gate10 +13.0% CRPS (slope change clean -.517 vs predicted -.465, noisy -.155 vs -.136), gate30 +18.8% (-.767/-.208 vs -.676/-.170), ungated control10 +4.2% (-.119/-.105 vs -.114/-.109). Probe fwd_50 edge cases analysed in run 296.\n')
```