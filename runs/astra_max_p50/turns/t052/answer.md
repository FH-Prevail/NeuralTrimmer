```python
# Hypothesis: the emerging-trend and noisy-trend circuits provide complementary repairs when their independently tested edits are combined.
p28=probe_table(28)
record("Pass29 isolated noise strength8: "+json.dumps(json.loads((W/"fwd_29/summary.json").read_text())["paired_edited_minus_original"]))
record("Pass28 synthetic effects:\n"+p28.round(5).to_string(index=False))
set_circuit(existing_strength=8, noise_strength=8)
combined_path=W/"candidate_combined_8"
combined_path.mkdir(exist_ok=True)
for name in edited():
    np.save(combined_path/(name+".npy"), load(name).numpy())
record("""Candidate combination: emerging-trend strength8 plus additional noise-circuit strength8, 35 neurons total in layers17–19.
Next tests: combined synthetic response, exploration origin6, and exploration origins12 and18. Then directional placebo and reversed-direction causal controls. No further dose increases planned. All 9379 confirmation IDs remain unused.""")
print("COMBINED EDITS SAVED", str(combined_path))
```
