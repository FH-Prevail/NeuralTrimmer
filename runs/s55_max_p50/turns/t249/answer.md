The earlier passes used explicit id lists, and each output folder holds `resid_19`, `attn_out_19`, `mlp_19`, `resid_20`, `forecast_q`, `y` and `meta.json`. The new requests use a length-range sample instead. With `sample: 2048` and a range holding at most 2,048 items, the request returns every item in the range. The first group is series of length 19-20 at origins 6 and 7, about 3,980 windows. These are among the shortest usable contexts, which are under-represented in the stored data.

```forward
{"type": "internals", "model": "original", "items": {"sample": 2048, "seed": 101, "min_length": 19, "max_length": 20}, "origins": [6, 7], "capture": {"resid": [19, 20], "mlp": [19], "attn_out": [19], "heads": false}, "positions": "last"}
```