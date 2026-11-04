The realized shift scales as expected: slope .67 versus v5, correlation .99, because the post-MLP RMSNorm dilutes the added output slightly. The offline strength sweep (shift scale .7 gave CRPS −15.9% and MASE −17.8% at the length mix) matches this real half-strength pass (−15.97% and −17.62%), so the offline strength curves can be trusted. Now the over-strength pass (lam' = 1.2).

```forward
{"type": "forecast", "model": "edited", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```