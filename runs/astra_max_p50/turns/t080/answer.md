```python
# Hypothesis: the held-out benefit persists at earlier origins, rather than being confined to the nearest historical window.
c46=confirmation_summary(46)
c47=confirmation_summary(47)
print("\nCONFIRMATION SO FAR")
print(pd.DataFrame(confirmation_results)[["origin","n","crps_pct","crps_delta","crps_se","mase_pct","mase_delta","mase_se"]].round(6).to_string(index=False))
for name,info in frozen_manifest["tensors"].items():
    assert hashlib.sha256(load(name).numpy().tobytes()).hexdigest()==info["sha256"]
print("Frozen weight hashes unchanged.")
```
