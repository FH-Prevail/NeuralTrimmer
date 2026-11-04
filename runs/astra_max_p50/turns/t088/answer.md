```python
# Hypothesis: the gain comes from a specific trend-suppression circuit, while long histories and abrupt changes remain limitations.
def subset_summary(original, modified, mask):
    n = int(mask.sum())
    denom = original["abs_y"][mask]
    numerator_delta = modified["ql_sum"][mask] - original["ql_sum"][mask]
    crps_ref = original["ql_sum"][mask].sum() / denom.sum()
    crps_delta = numerator_delta.sum() / denom.sum()
    influence = (numerator_delta - crps_delta * denom) / denom.mean()
    finite = mask & np.isfinite(original["mase"]) & np.isfinite(modified["mase"])
    delta_mase = modified["mase"][finite] - original["mase"][finite]
    mase_ref = original["mase"][finite].mean()
    return {
        "n": n, "crps_pct": float(100 * crps_delta / crps_ref),
        "crps_delta": float(crps_delta),
        "crps_se": float(influence.std(ddof=1) / np.sqrt(n)),
        "mase_pct": float(100 * delta_mase.mean() / mase_ref),
        "mase_delta": float(delta_mase.mean()),
        "mase_se": float(delta_mase.std(ddof=1) / np.sqrt(len(delta_mase)))
    }

original45, edited45 = load_reserved_pair(45)
breakdown = []
for category in sorted(set(original45["category"])):
    mask = original45["category"] == category
    if mask.sum() >= 2:
        breakdown.append({"group": str(category), **subset_summary(original45, edited45, mask)})
for label, lower, upper in [("length<=20", 0, 20), ("length21-40", 20, 40),
                            ("length41-80", 40, 80), ("length>80", 80, 10000)]:
    mask = (original45["context_length"] > lower) & (original45["context_length"] <= upper)
    breakdown.append({"group": label, **subset_summary(original45, edited45, mask)})
print("ORIGIN-6 RESERVED-SERIES BREAKDOWN:")
print(pd.DataFrame(breakdown).to_string(index=False, float_format=lambda value: f"{value:.6f}"))
(work / "final_origin6_breakdown.json").write_text(json.dumps(breakdown, indent=2))

causal_results = []
for pass_number, intervention in [
    (11, "30-neuron direction strength 1"),
    (13, "30-neuron direction strength 4"),
    (16, "30-neuron direction strength 8"),
    (31, "35-neuron final repair"),
    (40, "Matched orthogonal-direction control"),
    (42, "Reversed repair direction")
]:
    folder = work / f"fwd_{pass_number}"
    with np.load(folder / "forecast_original.npz", allow_pickle=True) as z:
        original = {key: z[key].copy() for key in z.files}
    with np.load(folder / "forecast_edited.npz", allow_pickle=True) as z:
        modified = {key: z[key].copy() for key in z.files}
    assert np.array_equal(original["item_id"], modified["item_id"])
    mask = np.isin(original["item_id"].astype(str), list(exploration_ids))
    causal_results.append({
        "pass": pass_number, "intervention": intervention,
        **subset_summary(original, modified, mask)
    })
print("\nCAUSAL TESTS ON EXPLORATION SERIES:")
print(pd.DataFrame(causal_results).to_string(index=False, float_format=lambda value: f"{value:.6f}"))
(work / "final_causal_results.json").write_text(json.dumps(causal_results, indent=2))

with np.load(work / "repair_directions.npz", allow_pickle=True) as directions:
    print("\nDIRECTION ARTIFACT FIELDS:", [(key, directions[key].shape) for key in directions.files])
print("\nDIRECTION CONSTRUCTION NOTES:")
start = notes.find("Next mechanism refinement")
print(notes[start:start + 1400])

for name, expected in manifest["tensors"].items():
    current = load(name).detach().cpu().contiguous()
    assert hashlib.sha256(current.numpy().tobytes()).hexdigest() == expected["sha256"]
print("\nFINAL WEIGHT HASHES: all match the pre-confirmation freeze.")
with (work / "notes.md").open("a") as handle:
    handle.write("\nFINAL CHOICE: retain candidate_combined_8 unchanged. "
                 "All three frozen hashes verified after pass50. "
                 "Causal and subgroup audits saved in final_causal_results.json "
                 "and final_origin6_breakdown.json.\n")
```
