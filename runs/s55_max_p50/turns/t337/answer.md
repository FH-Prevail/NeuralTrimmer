The ablation matches the prediction closely, with the shift measured as the change in the slope of the forecast's 6-step change on the trend-line drift:

| Trend type | Observed Δ | Predicted Δ |
|---|---|---|
| Clean | −0.517 | −0.465 |
| Irregular | −0.155 | −0.136 |

By regularity bin, the original's extrapolation slope runs from −0.52 for very irregular windows to +0.93 for monotone ones. Ablating the 10 neurons mainly removes the regular part, taking monotone windows from 0.93 to 0.40 and the 0.9–0.98 bin from 0.58 to 0.13.

Now the dose-response pass with the 30-neuron ablation, whose predicted removal is 0.68 clean and 0.17 irregular. I'm requesting only the edited model, since the original forecasts on these windows are already saved.

```forward
{"type": "forecast", "model": "edited", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```