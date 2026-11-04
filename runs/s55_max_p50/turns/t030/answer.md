The decomposition shows that the net response to recent increments (−0.23 summed over lags, against +0.46 for the actual) is the small difference between large opposing terms:

- The embedding writes strongly anti-momentum along the readout axis (−0.28).
- Many later sublayers write momentum along it: attention at layers 18 and 19, and MLPs 1, 3, 5, 11, 18 and 19, each between +0.05 and +0.08.

The early MLPs (0, 1, 2) write reversal specifically for non-smooth windows.

Before relying on this linear attribution, I want a causal check. I'll make a directional edit to the last MLP (layer 19), the cleanest case because only the heads sit downstream, and see whether the forecast slope changes as the attribution predicts. The edit scales only the readout-direction component of the sublayer's output. Because of the post-norm, that component is `post_ff_ln.scale ⊙ w`, so I'll add a rank-1 term to `ff1.weight` that scales the part of the MLP's output along that direction by (1+κ). With κ=+1 it doubles the component, predicting a forecast-slope change equal to that sublayer's own contribution (mean +0.033, larger for smooth windows). This is not a whole-tensor scaling. I'll build the edit, check its size, and save it.

```python
import torch
def dir_edit(W, post_scale, w, kappa):
    # W: (1280 out, in). Scale the component of the sublayer's *post-norm* output along readout direction w by (1+kappa).
    p = (post_scale * w); p = p / p.norm()
    return W + kappa * torch.outer(p, p @ W)
w_t = torch.tensor(w_eff, dtype=torch.float32)
l = 19
W0 = load_original(f'stacked_xf.{l}.ff1.weight'); s0 = load_original(f'stacked_xf.{l}.post_ff_ln.scale')
W1 = dir_edit(W0, s0, w_t, +1.0)
print('rel. change in weight (Frobenius):', float((W1-W0).norm()/W0.norm()))
p = (s0*w_t); p = p/p.norm()
print('component of output along p: original %.4f -> edited %.4f (row-space norm of p^T W)' % (float((p@W0).norm()), float((p@W1).norm())))
print('post_ff scale stats: min %.3f max %.3f mean %.3f' % (float(s0.min()), float(s0.max()), float(s0.mean())))
save_edit(f'stacked_xf.{l}.ff1.weight', W1)
print(edited())
```