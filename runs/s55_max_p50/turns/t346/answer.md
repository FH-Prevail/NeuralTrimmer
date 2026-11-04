Origin 15 over 12,746 windows: CRPS −14.0% (se ≈0.6%), MASE −17.1%, with every category improved. Combined with origins 6–12, the gain is stable at roughly −13% to −14% CRPS and −16% to −17% MASE even when the windows lie 9–15 years before the end of each series, and it is never harmful on average.

There is one forward pass left. Rather than another time slice, I'll use it for a final sanity probe on edge cases that could appear in the hidden series and that real windows barely cover:

- constant and all-zero series
- jumps and outliers
- extreme scales
- long series of 300 values, beyond what the decoder was calibrated on

The expectation is finite outputs, an exact zero shift for constant inputs (by flip symmetry), and scale-invariant behaviour. This run builds the probe request and prints it.

```python
# Hypothesis: edge cases give finite, sane forecasts under the final edit: constant/zero series get zero shift (flip symmetry), huge/tiny scales behave like the plain ramp, long (300) series do not get absurd shifts. Build probe request.
import numpy as np, json
rng = np.random.default_rng(5)
t20 = np.arange(20); t25 = np.arange(25)
irr_up = [100, 104, 99, 108, 112, 107, 118, 121, 115, 126, 131, 125, 136, 140, 134, 146, 150, 143, 156, 160]
S = {}
S['const13'] = [100.0] * 13
S['const30'] = [100.0] * 30
S['zeros20'] = [0.0] * 20
S['const_lastspike'] = [100.0] * 19 + [130.0]
S['const_firstspike'] = [130.0] + [100.0] * 19
S['step_up'] = [50.0] * 10 + [100.0] * 10
S['ramp'] = [float(v) for v in 100 + 5 * t20]
S['huge_ramp'] = [float(v) for v in 1e12 * (1 + 0.02 * t25)]
S['neg_ramp'] = [float(v) for v in -100 - 5 * t20]
S['exp_up'] = [float(v) for v in np.round(100 * 1.1 ** t25, 1)]
S['exp_down'] = [float(v) for v in np.round(100 * 0.9 ** t25, 2)]
S['irr_up'] = [float(v) for v in irr_up]
S['irr_down'] = [float(300 - v) for v in irr_up]
S['noisy_flat'] = [100., 108., 95., 104., 92., 106., 98., 110., 94., 103., 97., 107., 93., 105., 99., 101., 96., 109., 95., 104.]
S['tiny_ramp'] = [float(round(v, 8)) for v in 1e-6 * (100 + 5 * t20)]
S['outlier'] = [100., 102., 98., 101., 103., 99., 100., 1000., 101., 100., 102., 98., 101., 100., 99., 103., 100., 101., 99., 100.]
S['long_irr_up'] = [float(v) for v in np.round(100 + np.cumsum(0.8 + 3 * rng.standard_normal(300)))]
S['long_rw_flat'] = [float(v) for v in np.round(300 + np.cumsum(3 * rng.standard_normal(300)))]
names = list(S.keys())
req = {"type": "probe", "model": "both", "series": [S[k] for k in names], "horizon": 6}
json.dump({'names': names, 'req': req}, open('/work/probe_final_req.json', 'w'))
print(names)
print([len(S[k]) for k in names])
print(json.dumps(req, separators=(',', ':')))
```