The x-only variant is installed: only the two pair columns changed, 2×1280 entries per tensor. Now the forward pass on the same 18,000 windows as fwd_32 (the same sampled items and origins, so I can compare with the saved original forecasts).

```forward
{"type": "forecast", "model": "edited", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```