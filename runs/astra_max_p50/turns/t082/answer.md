```python
# Hypothesis: the submitted tensors still match the candidate frozen before held-out evaluation.
assert set(edited()) == set(manifest["tensors"])
integrity = []
for name, expected in manifest["tensors"].items():
    current = load(name).detach().cpu().contiguous()
    original = load_original(name).detach().cpu()
    digest = hashlib.sha256(current.numpy().tobytes()).hexdigest()
    changed = current != original
    columns = torch.where(changed.any(dim=0))[0].tolist()
    assert digest == expected["sha256"], (name, "Frozen hash mismatch")
    assert int(changed.sum()) == expected["changed_entries"]
    assert columns == expected["columns"]
    assert current.shape == original.shape and torch.isfinite(current).all()
    integrity.append({
        "tensor": name, "changed_columns": len(columns),
        "changed_entries": int(changed.sum()), "frozen_hash_matches": True
    })
print(pd.DataFrame(integrity).to_string(index=False))

confirmation_ids = set(map(str, manifest["confirmation_ids"]))
exploration_ids = set(map(str, manifest["exploration_ids"]))
assert confirmation_ids.isdisjoint(exploration_ids)
assert len(confirmation_ids | exploration_ids) == len(PRACTICE)

with np.load(work / "fwd_45" / "forecast_original.npz", allow_pickle=True) as saved:
    print("\nSAVED FORECAST FIELDS:")
    for key in saved.files:
        value = saved[key]
        print(key, value.shape, value.dtype,
              value.reshape(-1)[:3].tolist() if value.size <= 20000 else "")
confirmation_results = json.loads((work / "confirmation_results.json").read_text())
print("\nCONFIRMATION RESULTS FORMAT:", type(confirmation_results).__name__)
if isinstance(confirmation_results, dict):
    print("keys:", list(confirmation_results))
else:
    print("entries:", len(confirmation_results))
print("\nFrozen hashes and series split verified.")
```
