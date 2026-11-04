The first candidate edit is saved: two near-dead layer-19 neurons now form an exactly linear slope-to-forecast path. I'm running a paired forecast of edited against original on a sample of 9,000 items at origins 6 and 7. The per-window forecasts will let me measure offline, EXPL windows only, whether the realized shift is proportional to h times the slope. That checks the dose (target κ = 0.75) and the CRPS/MASE effect.

```forward
{"type":"forecast","model":"both","items":{"sample":9000,"seed":1},"origins":[6,7]}
```