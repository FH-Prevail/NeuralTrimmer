Using odd parts along the weights-based readout gives a clean picture. The embedding itself writes strongly anti-trend (about −0.07 in both smooth and noisy up-trending windows). The layer-19 MLP is the main smoothness-gated trend writer: its contribution is +0.07 in smooth windows and about 0 in noisy ones, and it accounts for half of the noisy-versus-smooth gap. ff1, ff0, ff18 and ff15 add more, and the attention outputs at layers 18 and 19 partly compensate. Along this readout a unit of stream change moves the forecast slope by 0.078, so changes of a few percent of one sublayer's output norm along it can shift T substantially.

Since ff19 is the biggest gated writer, I'll check whether its gating is concentrated in a few neurons, now using the weights-based direction and odd-symmetrised activations. For each neuron in layers 19, 18, 17 and 15 I'll compute (mean odd activation in smooth minus noisy up-windows) × (alignment of its ff1 column with the post-scaled readout direction) and look at the share carried by the top neurons.

```python
def odd_h(l):
    H = np.asarray(load_pass(f'mlp_{l}'), dtype=np.float32)
    return 0.5*(H[:,0,:]-H[:,1,:])
res_n = {}
for l in [19,18,17,15,1,0]:
    Ho = odd_h(l)
    Wl = load(f'stacked_xf.{l}.ff1.weight').numpy()
    p_ = scale_ff[l]*u_T
    align = Wl.T @ p_                         # weights-only alignment of each neuron's output column with readout (post-scale)
    dh = Ho[smooth2].mean(0) - Ho[noisy2].mean(0)
    S = dh*align
    res_n[l] = (S, dh, align, Ho)
    srt = np.argsort(-S)                      # largest positive = fires more in smooth & writes + trend
    cum = np.cumsum(np.sort(np.abs(S))[::-1])/np.abs(S).sum()
    print(f'layer {l:2d} sum S={S.sum():8.3f} | top5 (neuron, S): {[(int(j), round(float(S[j]),3)) for j in srt[:5]]} | share of sum|S| top10/50/200: {cum[9]:.2f} {cum[49]:.2f} {cum[199]:.2f}')
# detail for the dominant neurons of layer 19
S,dh,al,Ho = res_n[19]
top = np.argsort(-S)[:8]
print('layer 19 top neurons: idx | odd act smooth | noisy | align | S')
for j in top:
    print(int(j), round(float(Ho[smooth2,j].mean()),3), round(float(Ho[noisy2,j].mean()),3), round(float(al[j]),3), round(float(S[j]),3))
```