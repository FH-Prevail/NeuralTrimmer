Origin 12 over 15,232 windows: CRPS −12.8% (se ≈0.6%), MASE −16.9%, every category better. Short contexts (≤20) still gain 18.7%, while contexts longer than 40 are roughly neutral at this distance (CRPS +0.5% / +2.3% on 572 / 100 windows, MASE still negative). The decay of the CRPS gain is smooth and saturates around −13%:

| Origin | CRPS change |
|---|---|
| 6 | −19.3% |
| 7 | −18.7% |
| 9 | −13.2% |
| 12 | −12.8% |

Two passes remain. I'll use one on origin 15 to see whether the gain stays positive far from the end of the series.

```forward
{"type": "forecast", "model": "both", "items": "all", "origins": [15]}
```