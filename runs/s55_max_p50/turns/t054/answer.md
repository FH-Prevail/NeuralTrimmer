The probe results are back. For each synthetic series I'll compute the median forecast's trend ratio, defined as the forecast change from the last value divided by the continued straight-line change, for both the original and the edited model. For clean ramps this shows directly how trend extrapolation depends on context length.

```python
import numpy as np, json
P = json.load(open('/work/probe1_series.json')); tags=P['tags']; S=[np.array(s) for s in P['series']]
po = np.load('/work/fwd_4/probe_original.npy'); pe = np.load('/work/fwd_4/probe_edited.npy')
print(po.shape, pe.shape)
def info(i, arr):
    s=S[i]; n=len(s); last=s[-1]
    med = arr[i,:,4]
    return med
print('tag            n | slope ratio of median (f_h-last)/(5h) at h=1,3,6,12 ORIGINAL | EDITED  [ramps only: ideal=1]')
for i,t in enumerate(tags):
    s=S[i]; n=len(s)
    if t.startswith('ramp_up') or t.startswith('ramp_down') or t.startswith('zigzag'):
        step = 5.0 if not t.startswith('ramp_down') else -5.0
        o = info(i,po); e = info(i,pe)
        ro = [(o[h-1]-s[-1])/(step*h) for h in (1,3,6,12)]
        re = [(e[h-1]-s[-1])/(step*h) for h in (1,3,6,12)]
        print(f'{t:16s}{n:4d} |', np.round(ro,2), '|', np.round(re,2))
print()
print('other series: last value, median forecast at h=1,3,6,12 (original | edited)')
for i,t in enumerate(tags):
    if not (t.startswith('ramp_up') or t.startswith('ramp_down') or t.startswith('zigzag')):
        s=S[i]; o=info(i,po); e=info(i,pe)
        print(f'{t:14s} last={s[-1]:8.2f}', np.round(o[[0,2,5,11]],1), '|', np.round(e[[0,2,5,11]],1))
# interval widths at h=6 (q0.9-q0.1) in units of the series' sigma, ramps
print('\nwidth(q.9-q.1) at h=6 / std(context):')
for i,t in enumerate(tags):
    if t.startswith('ramp_up') or t.startswith('flat'):
        print(t, np.round((po[i,5,8]-po[i,5,0])/S[i].std(),2), np.round((pe[i,5,8]-pe[i,5,0])/S[i].std(),2))
```