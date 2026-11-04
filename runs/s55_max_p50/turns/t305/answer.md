The decoded shift is well described by a feedback law on exact quantities. In sigma units, shift ≈ 1.07·(6 × whole-context drift) − 0.53·(the model's own 6-step forecast change) + const, with R² = .62 on both all and HOLD windows. So the edit reads the drift that the model has under-extrapolated and subtracts what the model already predicts. The readout is spread out (the top 100 input dimensions carry only 59% and the top 100 neurons 67% of the variance), with 60% from the layer-19 input and 40% from the MLP hidden units. 

Now I'm testing the pieces with real weights on the same 18,000 windows as fwd_32. I install the "input readout only" variant (the pair neurons, with the hidden-unit readout removed) and define an evaluation helper for variants.

```python
with open('/work/notes.md','a') as f:
    f.write("""- (conv 8) probe fwd_33 (42 synthetic series, v5 .85 vs orig): all finite; scale-invariant (huge/tiny/neg ramps identical in |d| units); irregular RW with true drift +1/step: 6-step change orig +1.3 (n25) / +2.1 (n40) vs edit +6.7 / +5.8 (truth 6.0); clean ramps overshot ~+37% (edit 8.2 vs true 6.0 |d|; real windows with R2>=.995: still -21.7% CRPS, n=87); stationary AR1: no spurious trend (orig +.57 edit +.44); len150 synthetic RW got wrong-sign shift (decode noise at long L). Weak real spots: vol<.03 (n=41) CRPS +11.8%, Demographic vol<.1 (n=83) CRPS +18% (tight original fans) - <1% of windows.
- decoded 6-step shift (sigma, before lam .85) ~ 1.07*(6*dall) - 0.53*O6(model's own 6-step change) + .28 (R2 .62 all/.61 hold) => feedback law. Readout variance: x_n part 60%, MLP19 hidden part 40%, distributed (top100 dims 59% / top100 neurons 67%).
- build_edit(rho_x, beta_full, lam=1) reproduces installed v5 exactly (1e-7); ingredients_v5.npz rho_x/beta_full already include lam .85. ctxstats_v6 cols = [sd, mean, last, L].
- NEXT: real-weights ablation/dose-response on same 18000 windows as fwd_32 (items sample 9000 seed 1, origins 6,7; model edited only, compare with fwd_32 original): x-only, h-only, lam' 1.0/.5, sign reversed. Restore v5 .85 from /work/cand_v5_l85 afterwards.
""")
def load_pass(k, model='edited'):
    z = np.load(f'/work/fwd_{k}/forecast_{model}.npz', allow_pickle=True)
    assert (z['item_id']==ids).all() and (z['origin']==org).all(), 'window order differs from fwd_32'
    return z['q'].astype(np.float64)
def eval_variant(k, name):
    Qv = load_pass(k)
    out=[]
    for nm, m in [('allL13', ok), ('HOLD', ok&hold)]:
        c0=cr_bin(Qo,m); m0=ms_bin(Qo,m); w=weights_for(m)
        cw0,mw0 = metrics(Qo,m,w); cw1,mw1 = metrics(Qv,m,w)
        out.append(f"{nm}: CRPS {100*(cr_bin(Qv,m)/c0-1):+.2f}% MASE {100*(ms_bin(Qv,m)/m0-1):+.2f}% (len-mix: {100*(cw1/cw0-1):+.2f}/{100*(mw1/mw0-1):+.2f})")
    sh_v = (Qv[:,5,4]-Qo[:,5,4])/sdc; sh_f = (Qe[:,5,4]-Qo[:,5,4])/sdc
    mk = ok
    slope = (sh_v[mk]*sh_f[mk]).sum()/(sh_f[mk]**2).sum(); cc = np.corrcoef(sh_v[mk], sh_f[mk])[0,1]
    print(f"[{name}] "+' | '.join(out)+f" | shift6 vs v5: slope {slope:.2f} corr {cc:.2f}; mean|shift6| {np.abs(sh_v[mk]).mean():.2f} (v5 {np.abs(sh_f[mk]).mean():.2f})")
def to_t(a): return torch.tensor(np.asarray(a, dtype=np.float32))
# variant x-only: pair neurons only (h-part removed)
A_x, B_x = build_edit(rho_x, np.zeros(1280), lam=1.0)
save_edit('stacked_xf.19.ff0.weight', to_t(A_x)); save_edit('stacked_xf.19.ff1.weight', to_t(B_x))
print('installed x-only variant; edited():', edited())
print('check vs v5: |A_x-ff0e| max', np.abs(A_x-ff0e).max(), ' ff1 diff max', np.abs(B_x-ff1e).max())
```