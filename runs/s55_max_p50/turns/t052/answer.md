The regressions on real windows have low R², because the outcomes are noisy. Two facts matter for the design. First, flip invariance, the average of f(x) and flipped f(−x), cancels any constant up-drift. So the only way the network can express "series continue upward" is an odd trend extrapolation, which is exactly the part that is damped. Second, a clean test of how the model's trend response depends on context length needs synthetic series, because on real windows slope and length are tangled. I'll save the findings to the notes, then build a compact probe set: clean ramps of 8–96 values, down-ramps, zigzag-noisy ramps, flat series, exponential growth and level shifts. I'll print it as JSON so I can send one probe pass on both models, which also shows what my existing layer-19 edit does.

```python
import json, numpy as np
notes = """# Notes (TimesFM 2.5 yearly repair)
- split: md5(item_id)%1000 <500 -> EXPL, >=500 -> CONF (keep CONF untouched until confirmation)
- fwd_1: original on 18000 windows (9000 items x origins 6,7): CRPS .1389 MASE 3.89; coverage10-90 .53 (nominal .8); median below actual in 71%.
- fwd_2: INTERNALS (4096 windows, both flips, all layers, last patch). fwd_3: edited(only L19 ff1) vs original on same 18000: CRPS -0.41%, MASE -0.62% (small).
- offline post-hoc test (EXPL): f' = f + c*h*dall (dall=whole-context mean slope) gives CRPS .1385->.1211 (-12.6%), MASE 3.83->3.32 at c~0.75-1  => main failure = TREND DAMPING.
- damping depends on context length: model fraction of dall-slope extrapolated: L<=13: 0.04, 14-17: .32, 18-20: .57, 21-32: ~.68, 33-48: .97, 49-64: 1.4; actual ~1.3-2.0 everywhere. In sigma units model 6-step change from last ~0.1-0.3 sigma (L<=13: -0.1) vs actual 0.8-2.7.
- flip invariance cancels any constant drift => only odd trend-extrapolation can be repaired; down-trends continue less in M4 (actual ratio ~.5) than up-trends (~1.8).
- no final norm: resid_20 feeds heads directly. post_attn_ln/post_ff_ln RMSNorm => scaling ff1/out by constant is a no-op; only direction edits matter.
"""
open('/work/notes.md','w').write(notes)
def ramp(n,a=100,s=5): return [round(a+s*t,2) for t in range(n)]
S=[]; tags=[]
for n in [8,10,13,16,20,24,28,32,40,48,64,96]: S.append(ramp(n)); tags.append(f'ramp_up_{n}')
for n in [13,20,32]: S.append(ramp(n,600,-5)); tags.append(f'ramp_down_{n}')
for n in [13,20,32]: S.append([round(100+5*t+4*(-1)**t,2) for t in range(n)]); tags.append(f'zigzag_ramp_{n}')
for n in [13,20,32]: S.append([round(100+2*(-1)**t,2) for t in range(n)]); tags.append(f'flat_zigzag_{n}')
for n in [13,20,32]: S.append([round(100*1.07**t,2) for t in range(n)]); tags.append(f'exp7_{n}')
for n in [20,32]: S.append([100.0 if t<n//2 else 150.0 for t in range(n)]); tags.append(f'step_{n}')
json.dump({'tags':tags,'series':S}, open('/work/probe1_series.json','w'))
req = {"type":"probe","model":"both","series":S,"horizon":12}
s = json.dumps(req, separators=(',',':'))
print(len(S), 'series;', len(s), 'chars')
print(s)
```