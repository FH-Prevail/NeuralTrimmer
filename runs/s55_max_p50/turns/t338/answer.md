Dose-response is monotone. Ablating 30 gate neurons gives CRPS 0.1645 (+18.8%), MASE 4.826 (+23.3%) and forecast slope/recent −0.19, compared with +13.0% / +16.3% and −0.10 for 10 neurons and 0.24 for the original. This run checks the regression-slope change against the prediction for 30 neurons, then installs the control. The control is 10 ungated MLP19 neurons that help equally on clean and irregular trends and are disjoint from the gate sets. I predict a small, regularity-independent change from it (−0.11 on both).

```python
# Hypothesis: gate30 slope change ~ predicted (-.676 clean, -.170 noisy); control (ungated 10) changes clean and noisy slopes about equally and little. Analyze fwd_44, install ctrl10b.
import numpy as np, json, torch
A30 = ld(44, 'edited')
report('gate30 ablation (fwd_44)', A30, pred=(0.676, 0.170))
def crps_mase(R):
    taus = np.arange(1, 10) / 10; y = O['y']; f = R['q'].astype(float); yy = y[:, :, None]
    l = (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).sum(axis=(1, 2)) / 9
    return l.sum() / np.abs(y).sum()
print('CRPS orig %.5f  gate10 %.5f (%+.1f%%)  gate30 %.5f (%+.1f%%)' % (crps_mase(O), crps_mase(A10), 100 * (crps_mase(A10) / crps_mase(O) - 1), crps_mase(A30), 100 * (crps_mase(A30) / crps_mase(O) - 1)))
sets = json.load(open('/work/ablation_sets.json'))
W1 = load_original('stacked_xf.19.ff1.weight').clone()
W1[:, torch.as_tensor(np.array(sets['ctrl10b'], dtype=np.int64))] = 0
save_edit('stacked_xf.19.ff1.weight', W1)
print('edited now:', edited(), ' (control ctrl10b installed; predicted removal clean .114 noisy .109)')
with open('/work/notes.md', 'a') as fh:
    fh.write('- fwd_44: ABLATION gate30: CRPS .16451 (+18.8%), MASE 4.826 (+23.3%), fwd slope/recent -.19. gate10 slope change clean -.517 noisy -.155 vs predicted -.465/-.136 (orig clean .881 noisy -.258; by regularity bin dn .3-.5: -.52->-.58, .5-.7: -.24->-.40, .7-.9: .14->-.16, .9-.98: .58->.13, >.98: .93->.40).\n')
```