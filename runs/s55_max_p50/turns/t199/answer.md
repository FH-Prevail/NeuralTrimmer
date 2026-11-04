Batch composition has no effect: identical windows give original and edited forecasts that agree to 3e-5 relative across the two runs, and the h=6 shifts correlate at 0.9999999999. So my measurements carry over to the evaluation protocol.

The remaining gains I've found are each small:

- over-correction on very smooth series (about +0.3%)
- harm on long contexts (about +0.3%)
- decoder variance (about +0.5%)

A single refit of the decoder side could address all three at once: more training windows, and a target that is attenuated for very smooth series and for long contexts. The output pathway ω stays exactly as it is. I'll collect fresh internals of the original model on random series at origins 6 to 9, giving me about 50% held-out CONF windows for an honest offline check before anything touches the weights. This is the first of three such passes.

```forward
{"type": "internals", "model": "original", "items": {"sample": 1024, "seed": 21}, "origins": [6, 7, 8, 9], "capture": {"resid": [19, 20], "mlp": [19], "attn_out": [19], "heads": false}, "positions": "last"}
```