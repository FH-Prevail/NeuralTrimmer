```python
# Hypothesis: recent or accelerating growth is treated as a temporary departure from an older level.
ids_array = PRACTICE.item_id.astype(str).to_numpy()
for method in ["pandas", "default_rng"]:
    if method == "pandas":
        trial = set(PRACTICE.sample(n=9000, random_state=20261104).item_id.astype(str))
        smaller = set(PRACTICE.sample(n=4096, random_state=20261104).item_id.astype(str))
    else:
        rg = np.random.default_rng(20261104)
        trial = set(ids_array[rg.choice(len(ids_array), 9000, replace=False)])
        rg = np.random.default_rng(20261104)
        smaller = set(ids_array[rg.choice(len(ids_array), 4096, replace=False)])
    print(method, "exact exploration match", trial == explore_set,
          "4096 outside exploration", len(smaller-explore_set))

valid = features.scale > 1e-8
print("\nCORRECTED PATTERN MEANS:\n", features[valid].groupby("pattern")[
    ["mase","bias","recent","long","f_slope","y_slope","f_shift","y_shift","coverage"]
].mean().round(3).to_string())
features["acceleration"] = features.recent - features.long
features["accel_bin"] = pd.cut(features.acceleration, [-np.inf,-.5,-.1,.1,.5,np.inf])
print("\nACCELERATION:\n", features[valid].groupby("accel_bin", observed=True).agg(
    n=("id","size"), mase=("mase","mean"), bias=("bias","mean"),
    recent=("recent","mean"), long=("long","mean"),
    forecast=("f_slope","mean"), actual=("y_slope","mean")
).round(3).to_string())

onset_trace = []
for l in range(20):
    aa = odd(A[l])[11]
    ff = (odd(R[l+1])-odd(R[l])-odd(A[l]))[11]
    onset_trace.append({"layer":l, "onset_resid":odd(R[l])[11]@trend_dir,
                        "onset_attn":aa@trend_dir, "onset_ff":ff@trend_dir})
print("\nONSET TREND-DIRECTION TRACE:\n", pd.DataFrame(onset_trace).round(3).to_string(index=False))
with notes.open("a") as fh:
    fh.write("Clean linear synthetic medians extrapolate approximately correctly. "
             "Critical counterexample: 24 flat observations then values 2..9; median forecast "
             "[9.177,8.795,8.322,7.908,7.483,7.163] reverses new growth. "
             "Refined hypothesis: suppression of emerging/accelerating trends.\n")
```
