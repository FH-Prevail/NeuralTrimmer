```python
# Hypothesis: persistent, smooth trends account for much of the underforecasting and can be separated from noisy or reversing histories.
explore_ids = f1["item_id"].astype(str).tolist()
explore_set = set(explore_ids)
practice_by_id = {str(r.item_id): r for r in PRACTICE.itertuples(index=False)}
confirm_ids = [str(i) for i in PRACTICE.item_id if str(i) not in explore_set]

def ols_slope(a):
    a = np.asarray(a, dtype=float)
    t = np.arange(len(a), dtype=float)
    t -= t.mean()
    return float(t @ (a - a.mean()) / max(t @ t, 1e-12))

feature_rows = []
for i, iid in enumerate(explore_ids):
    x = np.asarray(practice_by_id[iid].history[:-6], float)
    y = f1["y"][i]
    q = f1["q"][i]
    scale = np.mean(np.abs(np.diff(x)))
    scale = max(scale, 1e-8)
    recent = ols_slope(x[-6:]) / scale
    long_slope = ols_slope(x[-min(12, len(x)):]) / scale
    changes = np.diff(x[-min(12, len(x)):])
    coherence = abs(np.sum(changes)) / max(np.sum(np.abs(changes)), 1e-8)
    feature_rows.append({
        "id": iid, "n": len(x), "scale": scale, "recent": recent,
        "long": long_slope, "coherence": coherence,
        "f_slope": ols_slope(q[:, 4]) / scale, "y_slope": ols_slope(y) / scale,
        "f_shift": (q[:, 4].mean() - x[-1]) / scale,
        "y_shift": (y.mean() - x[-1]) / scale,
        "bias": np.mean(q[:, 4] - y) / scale, "mase": f1["mase"][i],
        "ql_sum": f1["ql_sum"][i], "abs_y": f1["abs_y"][i],
        "width": np.mean(q[:, 8] - q[:, 0]) / scale,
        "coverage": np.mean((y >= q[:, 0]) & (y <= q[:, 8]))
    })
features = pd.DataFrame(feature_rows)
features["pattern"] = np.select(
    [(features.coherence > .7) & (features.recent > .3),
     (features.coherence > .7) & (features.recent < -.3),
     (features.long * features.recent < 0),
     (features.recent.abs() < .2)],
    ["persistent rise", "persistent fall", "reversal", "flat recent"], default="noisy trend"
)
summary = []
for name, g in features.groupby("pattern"):
    row = {"pattern": name, "n": len(g), "crps": g.ql_sum.sum()/g.abs_y.sum()}
    row.update(g[["mase", "bias", "recent", "f_slope", "y_slope", "f_shift", "y_shift", "width", "coverage"]].mean().to_dict())
    summary.append(row)
print(pd.DataFrame(summary).round(3).to_string(index=False))
print("\nBY HORIZON:", pd.DataFrame({
    "year": np.arange(1,7),
    "bias": ((f1["q"][:,:,4]-f1["y"])/features.scale.to_numpy()[:,None]).mean(0),
    "mase": (np.abs(f1["q"][:,:,4]-f1["y"])/features.scale.to_numpy()[:,None]).mean(0)
}).round(3).to_string(index=False))
print("\nCONFIRMATION RESERVED:", len(confirm_ids))
with notes.open("a") as fh:
    fh.write("\nExact exploration IDs fixed from pass 1 output; "
             f"{len(confirm_ids)} complementary series reserved.\n")
    fh.write(pd.DataFrame(summary).round(4).to_markdown(index=False) + "\n")
```
