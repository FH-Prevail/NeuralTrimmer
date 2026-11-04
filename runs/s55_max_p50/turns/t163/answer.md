The kernel state is gone, but /work/edited holds the unevaluated 6-pair per-horizon edit (v3c), and best_3 holds the confirmed v3b-1 edit (CRPS -17.0%, MASE -17.9%). My offline simulation predicted v3c would be about 2% better than v3b-1.

To test it, I'll forecast the exact same 18,000 windows as fwd_10 and fwd_11 (sample 9000, seed 1, origins 6 and 7) with both models. The original model's windows are identical, so I can compare v3c directly against the saved v3b-1 forecasts offline, and look at the clean CONF half separately, since the decoders were fitted only on EXPL items.

```forward
{"type": "forecast", "model": "both", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```