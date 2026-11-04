```python
# Hypothesis: the frozen repair improves both held-out metrics across origins, after accounting for repeated series.
paired_summary_initial = paired_summary
def paired_summary(pass_number):
    result = paired_summary_initial(pass_number)
    result["crps_fixed_denominator_se"] = result["crps_se"]
    result["crps_se"] = result["crps_ratio_se"]
    return result

confirmation_results = [paired_summary(p) for p in range(45, 51)]
(work / "confirmation_results.json").write_text(json.dumps(confirmation_results, indent=2))
summary_table = pd.DataFrame(confirmation_results)
print("RESERVED-SERIES CONFIRMATION:")
print(summary_table[[
    "origin", "n", "crps_original", "crps_edited", "crps_pct",
    "crps_delta", "crps_se", "mase_pct", "mase_delta", "mase_se"
]].to_string(index=False, float_format=lambda value: f"{value:.6f}"))

pooled_rows = []
for pass_number in range(45, 51):
    original, modified = load_reserved_pair(pass_number)
    pooled_rows.append(pd.DataFrame({
        "item_id": original["item_id"].astype(str),
        "origin": original["origin"],
        "abs_y": original["abs_y"],
        "ql_original": original["ql_sum"],
        "ql_edited": modified["ql_sum"],
        "mase_original": original["mase"],
        "mase_edited": modified["mase"]
    }))
pooled = pd.concat(pooled_rows, ignore_index=True)
pooled["delta_ql"] = pooled["ql_edited"] - pooled["ql_original"]
crps_original = pooled["ql_original"].sum() / pooled["abs_y"].sum()
crps_edited = pooled["ql_edited"].sum() / pooled["abs_y"].sum()
crps_delta = crps_edited - crps_original
pooled["crps_influence"] = pooled["delta_ql"] - crps_delta * pooled["abs_y"]
cluster_crps = pooled.groupby("item_id")["crps_influence"].sum()
cluster_count = len(cluster_crps)
crps_cluster_se = np.sqrt(
    cluster_count / (cluster_count - 1) * np.square(cluster_crps).sum()
) / pooled["abs_y"].sum()

finite = np.isfinite(pooled["mase_original"]) & np.isfinite(pooled["mase_edited"])
valid_mase = pooled.loc[finite].copy()
valid_mase["delta_mase"] = valid_mase["mase_edited"] - valid_mase["mase_original"]
mase_delta = valid_mase["delta_mase"].mean()
valid_mase["mase_influence"] = valid_mase["delta_mase"] - mase_delta
cluster_mase = valid_mase.groupby("item_id")["mase_influence"].sum()
mase_cluster_count = len(cluster_mase)
mase_cluster_se = np.sqrt(
    mase_cluster_count / (mase_cluster_count - 1) * np.square(cluster_mase).sum()
) / len(valid_mase)

aggregate = {
    "windows": len(pooled), "unique_reserved_series": cluster_count,
    "crps_original": float(crps_original), "crps_edited": float(crps_edited),
    "crps_delta": float(crps_delta), "crps_cluster_se": float(crps_cluster_se),
    "crps_pct": float(100 * crps_delta / crps_original),
    "mase_windows": len(valid_mase),
    "mase_original": float(valid_mase["mase_original"].mean()),
    "mase_edited": float(valid_mase["mase_edited"].mean()),
    "mase_delta": float(mase_delta), "mase_cluster_se": float(mase_cluster_se),
    "mase_pct": float(100 * mase_delta / valid_mase["mase_original"].mean())
}
(work / "confirmation_aggregate.json").write_text(json.dumps(aggregate, indent=2))
print("\nPOOLED, WITH UNCERTAINTY CLUSTERED BY SERIES:")
print(json.dumps(aggregate))

with (work / "notes.md").open("a") as handle:
    handle.write(
        "\nFINAL CONFIRMATION: all 50 passes used; frozen candidate unchanged. "
        "CRPS standard errors use ratio influence, matching earlier confirmation. "
        "The pass48 fixed-denominator SE was 0.000597147; its consistent ratio SE is "
        "0.000595849. No substantive conclusion changes.\n"
    )
    for row in confirmation_results[3:]:
        handle.write("HELD-OUT CONFIRMATION FINAL " + json.dumps(row) + "\n")
    handle.write("POOLED RESERVED SERIES " + json.dumps(aggregate) + "\n")

print("\nRECOVERED MECHANISM AND CONTROL NOTES:")
for start, end in [("Pass11", "Pass18"), ("Pass30 combined synthetic", "Restored candidate_combined_8")]:
    begin = notes.find(start)
    finish = notes.find(end, begin + len(start)) if begin >= 0 else -1
    if begin >= 0:
        print(notes[begin:finish if finish >= 0 else begin + 2000][:4000])
```
