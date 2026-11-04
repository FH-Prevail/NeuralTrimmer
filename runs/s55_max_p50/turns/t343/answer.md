Both checks pass:

- **Batch invariance:** the same 9,000 windows forecast in different batch compositions differ by at most 0.09 on a forecast scale of about 5,000. That is float rounding, so batching in the real evaluation will not change results.
- **Clean-hold gains with bootstrap intervals** (resampling items):

| Origin | CRPS change | CRPS 95% interval | MASE change | MASE 95% interval |
|---|---|---|---|---|
| 6 | −18.6% | [−20.5, −16.8] | −20.9% | [−22.1, −19.6] |
| 7 | −17.6% | [−19.6, −15.3] | −18.6% | [−20.0, −17.3] |

The best shift scale is 1.0 (0.9 at origin 7) for CRPS and 1.0–1.1 for MASE, so lam 0.7 is right where the data put it.

With the four remaining passes I'll map how the gain behaves as windows move further from the end of the series, using all items at origins 9, 11, 13 and 16. This does not change the decision, but it shows whether the edit would stay safe if the evaluation period were less trend-persistent than origins 6–7. Origin 9 first.

```forward
{"type": "forecast", "model": "both", "items": "all", "origins": [9]}
```