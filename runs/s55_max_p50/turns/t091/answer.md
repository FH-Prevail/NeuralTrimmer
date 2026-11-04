The key finding is that the model's extrapolation of the whole-context drift depends strongly on volatility. Over 6 steps it extrapolates +0.88 of the drift in smooth series but −0.55 in volatile ones, where it reverses the trend. v2 adds a roughly constant +0.45 and so leaves volatile windows unrepaired, while the actual fraction is about 1.3–1.6 in every bin. I'll record this in the notes and inspect what internals I have saved, to see whether a volatility-gated correction is feasible.

```python
import os, json, glob, numpy as np
with open('/work/notes.md','a') as f:
    f.write("""
## Progress (conversation 3)
- fwd_6 (v2, 18000 windows, items from BOTH halves) split offline: CONF CRPS -9.9% MASE -11.3%; EXPL -10.3% / -11.2% => v2 generalises (best_1 == /work/edited).
- Headroom after v2 (offline ridge post-hoc on fwd_6 medians, fit EXPL, test CONF): pooled linear corr (slope/dall/last diffs/level) only -0.7..-1.4% CRPS. But per-volatility-bin linear corr: -3.9% CRPS => remaining failure is VOLATILITY GATING.
- Fraction of 6-step whole-context drift (dall) extrapolated by median, by vol=std(diff(u)) (u=ctx/std): vol bins [0-.107,.107-.193,.193-.342,.342-.613,>.613]: orig .88/.64/.10/-.38/-.55 ; v2 1.33/1.11/.60/.02/-.35 ; actual 1.61/1.58/1.37/1.32/1.31. => original REVERSES drift in volatile series; v2 adds ~+.45 const, so volatile windows still unrepaired. Needed extra gain after v2 ~ .28/.47/.77/1.3/1.66 (~1.7*(1-exp(-vol/.35))).
- Gains by regularity dn=|dall|/mean|d|: monotone (dn>.95) -17% MASE, irregular (dn<.2) -0.9%. By vol bin: -16.6% (smoothest) ... -2.9% (most volatile).
- Global spread scale potential: s=1.6 gives CONF CRPS .1266->.1238 (-2.2%); coverage by h .73,.64,.58,.56,.52,.51 (intervals grow too slowly with horizon). Calibration best s=1 for smoothest vol bin, 1.6 for others.
- fwd_7 = internals(original) 4096 windows L>32: resid_19, attn_out_19, resid_20, forecast_q, y, meta. 
""")
print(sorted(os.listdir('/work/fwd_2'))[:80]); print(json.load(open('/work/fwd_2/meta.json')).keys() if os.path.exists('/work/fwd_2/meta.json') else 'no meta')
for n in ['resid_19','resid_20','mlp_19','attn_out_19','head_point_hidden']:
    p=f'/work/fwd_2/{n}.npy'
    if os.path.exists(p): print(n, np.load(p,mmap_mode='r').shape)
print([ (f,np.load(f'/work/fwd_7/{f}.npy',mmap_mode='r').shape) for f in ['resid_19','resid_20','attn_out_19','forecast_q','y']])
```