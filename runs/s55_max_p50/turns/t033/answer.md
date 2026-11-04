The calibration shows the attribution predicts the direction and pattern of the effect: the correlation between predicted and actual per-window change is 0.82, and smooth windows gain more than noisy ones. But the causal gain is only about 19% of the linear prediction. The regression readout is a poor guide to the heads' true sensitivity, because it picks up correlations that don't move the output. Edits therefore need a better handle on the directions the output heads actually read.

The heads' weights are fixed, but analysing them is allowed. The point head's skip path (`residual_layer`) reads the final stream linearly, with a row for each output step. I'll use the rows for the median at steps 1 and 6 to define a weights-based "6-step slope" direction. I'll check how well it explains the forecast slope on the saved windows, and how it aligns with my regression direction and with the heads' hidden path.

```python
Wr = load_original('output_projection_point.residual_layer.weight')   # (1280, 1280) ; rows = step*10 + quantile index
Wo_ = load_original('output_projection_point.output_layer.weight')
Wh_ = load_original('output_projection_point.hidden_layer.weight')
print(Wr.shape, Wo_.shape, Wh_.shape)
r_s = lambda s: s*10+5
u_T = ((Wr[r_s(5)] - Wr[r_s(0)])/5).numpy()
u_lvl0 = Wr[r_s(0)].numpy(); u_lvl5 = Wr[r_s(5)].numpy()
e20 = np.asarray(load_pass('resid_20'), dtype=np.float32)[:,0,:]
sk_T = e20@u_T
print('||u_T|| = %.4f   ||w_eff|| = %.4f   cos(u_T, w_eff) = %.3f' % (np.linalg.norm(u_T), np.linalg.norm(w_eff), u_T@w_eff/np.linalg.norm(u_T)/np.linalg.norm(w_eff)))
print('corr(skip-path slope readout, T) on ok windows: %.3f ; regression slope of T on it: %.3f' % (np.corrcoef(sk_T[ok2], T[ok2])[0,1], np.polyfit(sk_T[ok2], T[ok2], 1)[0]))
# hidden path: saved head hidden activations (after activation?), exact decomposition of the median 6-step slope
hp = np.asarray(load_pass('head_point_hidden'), dtype=np.float32)[:,0,:]
gT_h = ((Wo_[r_s(5)] - Wo_[r_s(0)])/5).numpy()
hid_T = hp@gT_h
print('corr(hidden-path readout, T): %.3f ; corr(skip+hidden, T): %.3f' % (np.corrcoef(hid_T[ok2], T[ok2])[0,1], np.corrcoef((sk_T+hid_T)[ok2], T[ok2])[0,1]))
print('sd of skip part %.4f, hidden part %.4f, T %.4f' % (sk_T[ok2].std(), hid_T[ok2].std(), T[ok2].std()))
</br>
```