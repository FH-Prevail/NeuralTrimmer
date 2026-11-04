```python
# Hypothesis: the main loss is conditional trend suppression, rather than a uniform forecast offset.
f1 = np.load("/work/fwd_1/forecast_original.npz", allow_pickle=True)
print("FORECAST ARRAYS:", {k: (f1[k].shape, str(f1[k].dtype)) for k in f1.files})
for k in f1.files:
    if f1[k].ndim <= 1:
        print(k, f1[k][:5] if f1[k].ndim else f1[k])
meta1_path = Path("/work/fwd_1/meta.json")
if meta1_path.exists():
    print("META:", meta1_path.read_text()[:2500])
print("\nTRANSFORMER SOURCE:\n", (root / "src/transformer.py").read_text()[:14500])
print("\nDENSE SOURCE:\n", (root / "src/dense.py").read_text()[:4500])

W = {n: load_original(n) for n in NAMES if n.startswith("stacked_xf.")}
weight_rows = []
for l in range(20):
    row = {"layer": l}
    for suffix, label in [
        ("ff0.weight", "ff0"), ("ff1.weight", "ff1"), ("attn.out.weight", "out"),
        ("post_ff_ln.scale", "postff"), ("post_attn_ln.scale", "postattn")
    ]:
        w = W[f"stacked_xf.{l}.{suffix}"]
        row[label + "_rms"] = float(w.square().mean().sqrt())
        row[label + "_max"] = float(w.abs().max())
    weight_rows.append(row)
print("\nWEIGHT SUMMARY:\n", pd.DataFrame(weight_rows).round(3).to_string(index=False))
notes.write_text(
    "# Annual-series transformer repair\n"
    "Before any evaluation, replaced the unused hash split with the fixed tool sample "
    "items={sample:9000,seed:20261104}; every other series is reserved for confirmation.\n"
    "Pass 1, original, exploration origin 6: CRPS 0.14125, MASE 3.98373, "
    "mean bias -2.93625 historical-change units, 10–90 coverage 0.52093, "
    "median forecast/recent slope 0.25385 versus actual/recent 1.04333.\n"
    "Hypothesis: conditional suppression of persistent annual trends. No edits yet.\n"
)
```
