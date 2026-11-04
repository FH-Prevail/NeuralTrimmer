The edit is saved: a 4.1% relative weight change that doubles the sublayer-19 MLP output component along the readout axis. Now I'll run a paired forecast on the same 18,000 windows as pass 1. The measured change in forecast slope per window, compared with the predicted change (this sublayer's own readout contribution on the matching internals windows), will test whether the linear attribution holds causally. The paired CRPS and MASE will show whether amplifying this component helps.

```forward
{"type": "forecast", "model": "both", "items": {"sample": 9000, "seed": 7}, "origins": [6, 7]}
```