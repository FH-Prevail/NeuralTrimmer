The edit is saved. Now the real test: a paired forward pass on exactly the same 18,000 windows as `fwd_10`, where v3a gave CRPS −15.0% and MASE −15.6%. Identical windows mean I can compare v3b-1 against v3a window by window offline, and the simulation predicts about −2% more.

```forward
{"type": "forecast", "model": "both", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```