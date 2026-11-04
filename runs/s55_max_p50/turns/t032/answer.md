The first dose of a causal check gives a small but consistent gain (CRPS −0.41%, MASE −0.62%, both many standard errors from zero), and it helps the 21–80 contexts and Finance and Macro most. The median "forecast slope over recent slope" statistic barely moved, though. To test the attribution properly I'll compare, window by window, the actual change in normalised forecast slope with the predicted change (this sublayer's own readout contribution), using the 4,096 windows that overlap with the internals capture.

```python
ze = np.load('/work/fwd_3/forecast_edited.npz', allow_pickle=True)
zo = np.load('/work/fwd_3/forecast_original.npz', allow_pickle=True)
# index windows by (item_id, origin)
key_e = {(str(i), int(o)): n for n,(i,o) in enumerate(zip(ze['item_id'], ze['origin']))}
pos = np.array([key_e[(str(i), int(o))] for i,o in zip(ids2, org2)])
qe = ze['q'].astype(float)[pos]; qo = zo['q'].astype(float)[pos]
print('orig forecasts identical to internals-pass forecasts?', np.abs(qo - q2).max())
zfc_e = (qe[:,:,4]-mu2[:,None])/sd2_[:,None]; zfc_o = (qo[:,:,4]-mu2[:,None])/sd2_[:,None]
T_e = (zfc_e[:,5]-zl2)/6; T_o = (zfc_o[:,5]-zl2)/6
dT = T_e - T_o
pred = contrib['ff19']            # predicted change if component doubled (kappa=+1): +contrib
m = ok2
print('mean dT %.4f, sd dT %.4f | predicted mean %.4f, sd %.4f' % (dT[m].mean(), dT[m].std(), pred[m].mean(), pred[m].std()))
b = np.polyfit(pred[m], dT[m], 1)
print('regress dT on predicted contrib: slope %.3f intercept %.4f, corr %.3f' % (b[0], b[1], np.corrcoef(pred[m], dT[m])[0,1]))
# also the full 6-step vector: change in each normalised forecast step
for h in range(6):
    dz = zfc_e[:,h]-zfc_o[:,h]
    print('h=%d mean change in normalised forecast %.4f, sd %.4f' % (h+1, dz[m].mean(), dz[m].std()))
# dependence of dT on smoothness
for nm, g_ in [('smooth up', smooth2), ('noisy up', noisy2)]:
    print(nm, 'mean dT %.4f  (pred %.4f)' % (dT[g_].mean(), pred[g_].mean()))
```