The architecture confirms what I need: `h' = post_ff_ln(ff1(silu(ff0(pre_ff_ln(a))))) + a`, with RMSNorm `x/sqrt(mean(x²)+1e-6)·scale`, and no final norm before the heads. So MLP19's direct effect on the forecast readout β is exactly `(β⊙γ19)·v / rms(v)` with `v = ff1·hidden`.

I'll now localise the "gated trend signal" in MLP19 at neuron level using the large internals set I already have (`X_v6.npy`: MLP-input and hidden activations per flip pass). For every MLP19 neuron this computes its direct contribution to the 6-step-change readout for clean (monotone) versus irregular up/down trends, in units where perfect extrapolation of the trend line equals 1. It then reports how concentrated the clean-minus-irregular gap is. That gives a concrete candidate set for a causal knock-out test.

```python
# Hypothesis: MLP19's trend-extrapolation signal is a gated circuit: a small set of neurons writes the slope signal along the forecast-change readout for clean (monotone) trends but is much weaker for irregular trends. Compute per-neuron direct attribution (flip-combined) per unit 6-step trend drift, clean vs noisy windows.
import numpy as np, pandas as pd, time
t0 = time.time()
W = pd.read_pickle('/work/W_v6.pkl'); print(type(W), getattr(W, 'shape', None)); print(W.columns.tolist() if hasattr(W, 'columns') else None)
X = np.load('/work/X_v6.npy', mmap_mode='r'); print('X', X.shape, X.dtype)
n = X.shape[0]
hist = dict(zip(PRACTICE.item_id.astype(str), PRACTICE.history))
beta = np.load('/work/beta_C6.npy').astype(np.float64)
W1 = load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float64)   # (1280 out, 1280 hidden)
gam = load_original('stacked_xf.19.post_ff_ln.scale').numpy().astype(np.float64)
d = beta * gam
u = W1.T @ d                      # (1280,) per-hidden-neuron readout weight (before rms division)
# window features
sl = np.zeros(n); dn = np.zeros(n); Lw = np.zeros(n, int)
for i in range(n):
    h = np.asarray(hist[str(W['item'].iloc[i])], float); k = int(W['origin'].iloc[i]); c = h[:len(h) - k]
    Lw[i] = len(c); sd = c.std()
    if sd <= 0 or len(c) < 4: continue
    cc = c[-32:] / sd; t = np.arange(len(cc)); t = t - t.mean()
    sl[i] = 6 * (t @ (cc - cc.mean())) / (t @ t)          # 6-step drift of the OLS trend line, in sigma units
    dd = np.diff(c); dn[i] = abs(c[-1] - c[0]) / max(np.abs(dd).sum(), 1e-12)   # |net change| / sum|d|  (1 = monotone)
print('features done', round(time.time() - t0, 1))
# per-neuron flip-combined direct contribution A (n,1280) in chunks, accumulate regressions by group
def grp(mask): return mask
clean = (dn > 0.95) & (np.abs(sl) > 0.3) & (Lw >= 13)
noisy = (dn > 0.3) & (dn < 0.8) & (np.abs(sl) > 0.3) & (Lw >= 13)
print('n clean', int(clean.sum()), 'n noisy', int(noisy.sum()))
Sxy = {g: np.zeros(1280) for g in ['clean', 'noisy', 'all']}; Sxx = {g: 0.0 for g in Sxy}
tot_clean = []; tot_noisy = []
masks = {'clean': clean, 'noisy': noisy, 'all': (Lw >= 13) & (np.abs(sl) > 0.05)}
CH = 4000
for a in range(0, n, CH):
    b = min(n, a + CH)
    Xc = np.asarray(X[a:b], dtype=np.float32)        # (m,2,2560)
    H = Xc[:, :, 1280:].astype(np.float64)           # hidden (m,2,1280)
    V = H @ W1.T                                     # (m,2,1280)
    rms = np.sqrt((V ** 2).mean(-1) + 1e-6)          # (m,2)
    C = (H * u[None, None, :]) / rms[:, :, None]     # (m,2,1280)
    A = 0.5 * (C[:, 0] - C[:, 1])                    # flip-combined contribution (m,1280)
    s = sl[a:b]
    for g, mk in masks.items():
        mm = mk[a:b]
        if mm.sum() == 0: continue
        Sxy[g] += (A[mm] * s[mm, None]).sum(0); Sxx[g] += (s[mm] ** 2).sum()
    if a == 0:
        print('chunk0: corr(sum A, slope) =', np.corrcoef(A.sum(1)[masks['all'][a:b]], s[masks['all'][a:b]])[0, 1])
coef = {g: Sxy[g] / Sxx[g] for g in Sxy}
print('TOTAL M19 direct contribution per unit 6-step trend drift: clean %.3f  noisy %.3f  all %.3f' % (coef['clean'].sum(), coef['noisy'].sum(), coef['all'].sum()))
gate = coef['clean'] - coef['noisy']
print('gap total %.3f' % gate.sum())
order = np.argsort(-gate)
cum = np.cumsum(gate[order]) / gate.sum()
for K in [1, 3, 5, 10, 20, 50, 100, 200, 400]:
    print(f'top {K:3d} neurons by gate: share of clean-noisy gap {cum[K - 1]:.2f} | clean {coef["clean"][order[:K]].sum():.3f} noisy {coef["noisy"][order[:K]].sum():.3f}')
print('top 12 neurons (k, clean, noisy):', [(int(k), round(float(coef['clean'][k]), 3), round(float(coef['noisy'][k]), 3)) for k in order[:12]])
np.savez('/work/mlp19_attr.npz', coef_clean=coef['clean'], coef_noisy=coef['noisy'], coef_all=coef['all'], u=u)
print('time', round(time.time() - t0, 1))
```