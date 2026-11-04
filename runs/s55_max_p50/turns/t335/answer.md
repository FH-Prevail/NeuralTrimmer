The gate-10 ablation is installed on original weights, with only ff1 changed (12,800 entries). The model's linear prediction is that clean-trend extrapolation drops by 0.47 and irregular by 0.14. This pass runs the original and the ablated model on the same 18,000 windows I used before (9,000 items, origins 6 and 7), so the regularity-bin analysis can compare directly with the saved original forecasts.

```forward
{"type": "forecast", "model": "both", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```