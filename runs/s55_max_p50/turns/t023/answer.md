The noisy-versus-smooth difference in the forecast slope among up-trending windows (−0.22 in total) is spread across many components:

- Early: ff0, ff1 and ff2, plus the embedding, which can't be edited.
- Late: ff15, ff17, ff18 and ff19, which contribute positively in smooth windows (about +0.03 to +0.05 each) and almost nothing in noisy ones.

The two attention layers 18 and 19 partly compensate.

So the model's trend continuation appears gated by smoothness. Before choosing an edit I want to know how concentrated this is at the neuron level. For layers 0, 1, 2, 15, 17, 18 and 19, I'll rank MLP neurons by (activation difference between noisy and smooth up-windows) × (static alignment of the neuron's ff1 column with the readout direction after the post-norm scale). If a few neurons carry most of the signal, neuron-level edits are viable. This uses saved activations and weights only, not any layer computation.

```python
scale_ff = {l: load(f'stacked_xf.{l}.post_ff_ln.scale').numpy() for l in range(20)}
def neuron_scores(l, grp_a, grp_b):
    H = np.asarray(load_pass(f'mlp_{l}'), dtype=np.float32)[:,0,:]     # x-pass, (n,1280)
    Wl = load(f'stacked_xf.{l}.ff1.weight').numpy()                     # (1280 out, 1280 hidden)
    p = scale_ff[l]*w_eff                                               # readout direction in pre-scale space
    align = Wl.T @ p                                                    # (1280,) weights-only
    dh = H[grp_a].mean(0) - H[grp_b].mean(0)
    return dh*align, dh, align, H
out = {}
for l in [0,1,2,15,17,18,19]:
    S, dh, al, H = neuron_scores(l, noisy2, smooth2)
    order = np.argsort(S)
    tot_abs = np.abs(S).sum()
    top = np.sort(np.abs(S))[::-1]
    cum = np.cumsum(top)/tot_abs
    out[l]=(S, dh, al)
    print(f'layer {l:2d}: sum S={S.sum():8.3f}  most negative 5: {[(int(j), round(float(S[j]),3)) for j in order[:5]]}  | top-10 / top-50 / top-200 share of sum|S|: {cum[9]:.2f} {cum[49]:.2f} {cum[199]:.2f}')
```