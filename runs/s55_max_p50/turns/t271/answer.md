v5 is installed in `/work/edited`. The real test is a paired forecast pass on the same 18,000 windows as fwd_26 (sample 9000, seed 1, origins 6 and 7), so I can compare v5 with the original directly. Offline I can split by item to compare v5 with v4b on the hold-out items, which neither decoder saw.

```forward
{"type": "forecast", "model": "both", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```