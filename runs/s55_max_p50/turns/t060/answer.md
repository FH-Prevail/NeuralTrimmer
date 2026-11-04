The slope is almost perfectly readable from the residual stream at every depth. A linear probe on the RMS-normalized residual predicts the OLS slope in σ units with R² = 0.99 at layer 0 and 0.89 on held-out windows even at layer 19. So the network has a clean "trend slope" feature, and the damping is in how that feature gets converted into a forecast. The largest single gap sits in layer 19's MLP, which is adjacent to the output and easiest to reason about. I'll attribute that MLP's clean-versus-noisy gap to individual neurons, using the saved hidden activations and the original ff1 and post-norm weights, with the odd (flip-antisymmetric) part and the same readout β. If a small set of neurons carries it, those neurons are the mechanism.

```python
import numpy as np, torch
ff1_o = load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float64)    # (1280 out, 1280 in=neurons)
s19  = load_original('stacked_xf.19.post_ff_ln.scale').numpy().astype(np.float64)
act19 = np.load('/work/fwd_2/mlp_19.npy').astype(np.float64)                      # (4096,2,1280)
y19 = act19 @ ff1_o.T
rms19 = np.sqrt((y19**2).mean(-1, keepdims=True)+1e-6)
out19 = s19*y19/rms19
mo = (Lr[20]-Lr[19]-At[19]).astype(np.float64)
print('check MLP19 output reconstruction: max abs diff', np.abs(out19-mo).max(), ' mean abs of mo', np.abs(mo).mean())
print('rms(y19) mean/min/max', rms19.mean(), rms19.min(), rms19.max(), ' |s19| mean/max', np.abs(s19).mean(), np.abs(s19).max())
g = (beta*s19) @ ff1_o                          # (1280 neurons): readout weight per unit of neuron activation (before /rms)
cj = act19*g[None,None,:]/rms19                 # (4096,2,1280) per-neuron contributions to readout
cj_odd = (cj[:,0,:]-cj[:,1,:])/2
def pu_neuron(mask):
    return (cj_odd[mask]*ns2[mask,None]).sum(0)/(ns2[mask]**2).sum()
pun_c, pun_n = pu_neuron(clean), pu_neuron(noisy)
gap_n = pun_n - pun_c
print('sum over neurons: clean', pun_c.sum().round(3), 'noisy', pun_n.sum().round(3), ' (should match M19 row 1.78 / 0.29)')
order = np.argsort(gap_n)
print('top-15 neurons by gap (noisy-clean):')
for j in order[:15]: print(j, 'clean', pun_c[j].round(3), 'noisy', pun_n[j].round(3), 'gap', gap_n[j].round(3))
cum = np.cumsum(np.sort(gap_n))
print('cumulative gap by the k most negative neurons:', {k: round(cum[k-1],2) for k in (5,10,20,50,100,200,400)}, ' total gap', gap_n.sum().round(2))
print('positive-gap side (neurons contributing more in noisy): sum', gap_n[gap_n>0].sum().round(2), ' n', (gap_n>0).sum())
```