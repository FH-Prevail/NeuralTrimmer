The fit is well calibrated across the origins that matter. Optimal strength is 1.0 at origins 6–7 and about 0.8 at 8–9, and the slope of the clipped optimal shift on my prediction is 1.05 and 1.04. The weak spot is the late-origin, long-context windows (origins ≥ 10, all L ≥ 40). Their optimum is 0.4 because they come from a weaker-trend time slice, so no origin reweighting is needed for origin 0.

Next, more decoder data. Decode R² rose by about 0.02 when training windows grew 1.7×, and the targets need no future values, so any window works. I'll collect several more internals passes of the original model with random items (both halves) at origins 6–9, half of them restricted to longer series so the 40+ context regime is covered. EXPL windows extend the training set; CONF windows extend the validation set. First pass:

```forward
{"type": "internals", "model": "original", "items": {"sample": 1024, "seed": 201}, "origins": [6, 7, 8, 9], "capture": {"resid": [19, 20], "mlp": [19], "attn_out": [19]}, "positions": "last"}
```