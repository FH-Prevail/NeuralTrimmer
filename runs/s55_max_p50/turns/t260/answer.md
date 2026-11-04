The simulator is validated against the real forward pass. On the 12,339 windows shared with fwd_26, the real v4b change is -18.99% CRPS and -20.98% MASE, and the simulated one is -18.70% and -20.80%. On the confirmation part the numbers are -17.58/-20.20 (real) and -17.12/-19.93 (simulated), so the simulator is slightly pessimistic. The realized v4b profile over the horizon is [.124, .282, .46, .66, .83, 1] and the realized 6-step shift is 0.83 × T. So I can evaluate any new decoder offline before spending a forward pass.

For the label-informed distillation, v4b mixed a gated-linear "oracle" on 30 exact context features with the clipped label-optimal shift. The feature code was lost with the kernel restart, and the 12k newest windows have no features. I'll try to reconstruct the feature definitions from `F_v4` by comparing candidate formulas with the stored columns on the first windows.

```python
# Reverse-engineer exact-feature definitions from F_v4 (first 17822 rows of W6 are the v4 windows).
pd.set_option('display.width',250); pd.set_option('display.max_columns',50)
print(F4.describe().T[['mean','std','min','max']].round(3).to_string())
print('src of first 17822 rows:', W6.src.iloc[:17822].unique())
i0 = 0
s,o = W6.item_s.iloc[i0], int(W6.origin.iloc[i0]); h_=hist.loc[s]; c = h_[:len(h_)-o]
print('window0', s, o, 'L', len(c), 'F4 row0:\n', F4.iloc[i0].round(4).to_dict())
mu_, sd_ = c.mean(), c.std(); u = (c-mu_)/sd_; du = np.diff(u)
print('cand: mu',mu_,'sd',sd_,'std ddof1',c.std(ddof=1),'last',c[-1],'madraw',np.mean(np.abs(np.diff(c))),'mad',np.mean(np.abs(du)),'vol',du.std(),'mean du*6',6*du.mean(),
      'last diffs',du[-3:][::-1], 'u[-1]', u[-1], 'fu', (du>0).mean(), 'log L', np.log(len(c)))
```