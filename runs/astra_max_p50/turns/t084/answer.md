```python
# Hypothesis: the origin-24 gain also holds on reserved series, with a paired effect larger than its uncertainty.
paired_cache = {}

def load_reserved_pair(pass_number):
    if pass_number not in paired_cache:
        folder = work / f"fwd_{pass_number}"
        with np.load(folder / "forecast_original.npz", allow_pickle=True) as z:
            original = {key: z[key].copy() for key in z.files}
        with np.load(folder / "forecast_edited.npz", allow_pickle=True) as z:
            modified = {key: z[key].copy() for key in z.files}
        for key in ["item_id", "origin", "y", "abs_y", "context_length"]:
            assert np.array_equal(original[key], modified[key]), (pass_number, key)
        mask = np.isin(original["item_id"].astype(str), list(confirmation_ids))
        paired_cache[pass_number] = (
            {key: value[mask] for key, value in original.items()},
            {key: value[mask] for key, value in modified.items()}
        )
    return paired_cache[pass_number]

def paired_summary(pass_number):
    original, modified = load_reserved_pair(pass_number)
    n = len(original["item_id"])
    assert len(set(original["item_id"].astype(str))) == n
    denominator = original["abs_y"].sum()
    delta_numerator = modified["ql_sum"] - original["ql_sum"]
    crps_original = original["ql_sum"].sum() / denominator
    crps_edited = modified["ql_sum"].sum() / denominator
    crps_delta = delta_numerator.sum() / denominator
    fixed_contributions = delta_numerator / original["abs_y"].mean()
    ratio_influence = (
        delta_numerator - crps_delta * original["abs_y"]
    ) / original["abs_y"].mean()

    finite = np.isfinite(original["mase"]) & np.isfinite(modified["mase"])
    delta_mase = modified["mase"][finite] - original["mase"][finite]
    result = {
        "pass": pass_number, "origin": int(original["origin"][0]), "n": n,
        "crps_original": float(crps_original),
        "crps_edited": float(crps_edited),
        "crps_delta": float(crps_delta),
        "crps_se": float(fixed_contributions.std(ddof=1) / np.sqrt(n)),
        "crps_ratio_se": float(ratio_influence.std(ddof=1) / np.sqrt(n)),
        "crps_pct": float(100 * crps_delta / crps_original),
        "mase_n": int(finite.sum()),
        "mase_original": float(original["mase"][finite].mean()),
        "mase_edited": float(modified["mase"][finite].mean()),
        "mase_delta": float(delta_mase.mean()),
        "mase_se": float(delta_mase.std(ddof=1) / np.sqrt(finite.sum())),
        "crps_better": int((delta_numerator < 0).sum()),
        "crps_worse": int((delta_numerator > 0).sum())
    }
    result["mase_pct"] = 100 * result["mase_delta"] / result["mase_original"]
    return result

check45 = paired_summary(45)
previous45 = next(row for row in confirmation_results if row["pass"] == 45)
print("SE CONSISTENCY:", {
    "previous": previous45["crps_se"],
    "fixed_denominator": check45["crps_se"],
    "ratio_influence": check45["crps_ratio_se"]
})
result48 = paired_summary(48)
confirmation_results = [r for r in confirmation_results if r["pass"] != 48] + [result48]
(work / "confirmation_results.json").write_text(json.dumps(confirmation_results, indent=2))
with (work / "notes.md").open("a") as handle:
    handle.write("\nHELD-OUT CONFIRMATION " + json.dumps(result48) + "\n")
print("RESERVED-SERIES RESULT", json.dumps(result48))
```
