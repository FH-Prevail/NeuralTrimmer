v3a is now in /work/edited (v2 is saved as best_1). I'll run the paired forecast on exactly the windows of the v2 evaluation (sample of 9,000 items, seed 1, origins 6 and 7) for a like-for-like comparison with v2's −10.1% CRPS and −11.2% MASE.

```forward
{"type":"forecast","model":"both","items":{"sample":9000,"seed":1},"origins":[6,7]}
```