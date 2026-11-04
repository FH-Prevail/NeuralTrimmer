Now v3a is loaded as the edit. I'll run it on exactly the same 20,000 windows as fwd_15 (2,500 sampled series of length 30-50, seed 5, origins 6-13). That gives original, v3a and v3b-1 side by side per time slice, so I can judge how the richer decoder generalizes across slices and pick between v3b-1 and a mix.

```forward
{"type": "forecast", "model": "edited", "items": {"sample": 2500, "seed": 5, "min_length": 30, "max_length": 50}, "origins": [6, 7, 8, 9, 10, 11, 12, 13]}
```