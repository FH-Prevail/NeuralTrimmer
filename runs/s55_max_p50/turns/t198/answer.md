The check turned up two things.

- **Tail structure.** The worst 5% of windows hold 22% of the MASE. In them the actual 6-step move along the trend is 4.2σ against a v3b-1 forecast of 0.87σ, and 84% continue the trend. These are explosive continuations that no feature in the context signals, so they are not a repairable bias.
- **Over-correction on smooth series.** For the smoothest 5% of windows (vol below the 5th percentile) the optimum is clearly below λ=1: CRPS is -19.4% at λ=0.75 but only -13.8% at λ=1.0. The original already extrapolates clean ramps, so the extra push over-shoots. Fixing that is worth only about 0.3% overall.

I'm now checking something that could matter more for the real evaluation. The evaluation runs in batches of 1,024 with left-padding, and the batch composition will differ from mine. If the original or edited forecast of a given window depends on which other series share its batch, my results aren't reproducible. I can test this for free. Windows with the same (item, origin) appear in both fwd_11 and fwd_15 under different batch compositions and lengths, so I'll compare their forecasts directly.

```python
o15, e15 = lf(15,'original'), lf(15,'edited')
key11 = {(s,int(k)):i for i,(s,k) in enumerate(zip(o11['item_id'], o11['origin']))}
pairs = [(key11[(s,int(k))], j) for j,(s,k) in enumerate(zip(o15['item_id'], o15['origin'])) if (s,int(k)) in key11]
print('overlapping windows between fwd_11 and fwd_15:', len(pairs))
if pairs:
    i11 = np.array([p[0] for p in pairs]); j15 = np.array([p[1] for p in pairs])
    for nm, a, b in [('original', o11['q'][i11].astype(float), o15['q'][j15].astype(float)), ('edited v3b1', e11['q'][i11].astype(float), e15['q'][j15].astype(float))]:
        scale_ = np.abs(o11['y'][i11]).mean(1)[:,None,None]+1e-9
        d_ = np.abs(a-b)/scale_
        print(f'{nm}: max rel diff {d_.max():.2e}, median {np.median(d_):.2e}, share windows with rel diff > 1e-3: {(d_.max(axis=(1,2))>1e-3).mean():.4f}, >1e-2: {(d_.max(axis=(1,2))>1e-2).mean():.4f}')
    # edit effect consistency: shift (edited-orig median h=6) in the two runs
    s11 = e11['q'][i11][:,5,4]-o11['q'][i11][:,5,4]; s15 = e15['q'][j15][:,5,4]-o15['q'][j15][:,5,4]
    print('corr of h=6 median shift across the two runs:', np.corrcoef(s11,s15)[0,1], ' max abs diff / mean |shift|:', np.abs(s11-s15).max()/np.abs(s11).mean())
    ctx_o = o11['context_length'][i11]
    print('context lengths of overlap: min/median/max', ctx_o.min(), np.median(ctx_o), ctx_o.max())
```