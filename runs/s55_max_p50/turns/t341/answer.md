The control confirms the gating story: ablating 10 ungated neurons shifts the clean and irregular slopes by −0.119 and −0.105, against predictions of −0.114 and −0.109. That is the same reduction in both regimes, so the regularity contrast is unchanged. The gate neurons, in contrast, remove mostly the clean-trend part. `/work/edited` is restored and byte-identical to `best_5` (final edit, lam 0.7).

Next is the integrity check on the restored weights. This runs the edited model on all items at origin 6 again and must reproduce the earlier result for the final edit exactly (CRPS 0.11239, MASE 3.08459).

```forward
{"type": "forecast", "model": "edited", "items": "all", "origins": [6]}
```