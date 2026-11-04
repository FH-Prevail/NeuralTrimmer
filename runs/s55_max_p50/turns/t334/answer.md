The neuron-level localisation turned out sharp. In units where perfect extrapolation of the trend line equals 1:

- **MLP19 contribution:** its direct contribution along the forecast-change readout is 0.50 for clean (monotone) trends but only 0.11 for irregular ones.
- **Concentration:** about 10 of its 1,280 neurons carry 85% of that clean-minus-irregular gap. Those 10 give 0.47 of the 0.50 clean-trend contribution but are only ~30% as effective on irregular trends.

So the layer has a small, gated trend-extrapolation circuit whose gate is mostly closed for irregular trends.

I'll now test this causally on the original network. First I temporarily install an ablation of exactly those top-10 neurons, zeroing their ff1 output columns on original weights, and run it on real windows. The model's prediction is that clean-trend extrapolation falls by about 0.47 and irregular by about 0.14. I'll also prepare a 30-neuron dose and an ungated control set of 10 neurons that help equally on clean and irregular trends. Because `/work/edited` will temporarily hold ablations, this run first writes a restore warning and recipe to the notes.

```python
# Hypothesis (causal test of localisation): zeroing the 10 top "gate" neurons of MLP19 (ff1 columns) in the ORIGINAL model should cut the extrapolation of clean trends by ~0.47 (per unit 6-step drift) and irregular ones by ~0.14; an ungated control set should cut both equally. Install gate10 ablation (temporary!).
import numpy as np, json, torch
with open('/work/notes.md', 'a') as fh:
    fh.write('\n- (conv 9) NEURON LOCALISATION (X_v6, 40182 windows): M19 direct contribution along beta_C6 per unit 6-step trend drift (perfect extrapolation=1): clean .499, noisy(irregular) .113; top-10 neurons by gate (clean-noisy) = 85% of gap: [1236,696,706,192,343,1194,861,521,1104,226] (clean .465, noisy .136). /work/mlp19_attr.npz, /work/ablation_sets.json.\n'
             '- !!! TEMPORARY: from here /work/edited holds ABLATION experiments (zeroed ff1 columns on ORIGINAL weights). BEFORE FINISHING RESTORE FINAL EDIT = /work/best_5 : for n in [ff0.weight, ff1.weight of stacked_xf.19]: save_edit(n, torch.from_numpy(np.load(f"/work/best_5/{n}.npy"))) ; verify md5 vs best_5 !!!\n')
at = np.load('/work/mlp19_attr.npz'); cc = at['coef_clean']; cn = at['coef_noisy']; gate = cc - cn
order = np.argsort(-gate)
gate10 = order[:10]; gate30 = order[:30]
mn = np.minimum(cc, cn)
pool = np.where((cc > 0) & (cn > 0) & (np.abs(gate) < 0.5 * mn))[0]
ctrl10 = pool[np.argsort(-mn[pool])[:10]]
pred = lambda S: (round(float(cc[S].sum()), 3), round(float(cn[S].sum()), 3))
print('gate10', gate10.tolist(), 'pred removed (clean, noisy):', pred(gate10))
print('gate30 pred:', pred(gate30), ' ctrl10', ctrl10.tolist(), 'pred:', pred(ctrl10))
json.dump({'gate10': gate10.tolist(), 'gate30': gate30.tolist(), 'ctrl10': ctrl10.tolist()}, open('/work/ablation_sets.json', 'w'))
W1 = load_original('stacked_xf.19.ff1.weight').clone()
W1[:, torch.as_tensor(gate10.astype(np.int64))] = 0
drop_edit('stacked_xf.19.ff0.weight')
save_edit('stacked_xf.19.ff1.weight', W1)
print('edited now:', edited())
```