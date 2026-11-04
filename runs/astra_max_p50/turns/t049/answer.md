```python
# Hypothesis: the additional circuit has a consistent dose-response through strength eight, with limited effects on nontrending controls.
p26 = probe_table(26)
record("Pass27 isolated noise strength4: "+json.dumps(json.loads((W/"fwd_27/summary.json").read_text())["paired_edited_minus_original"]))
record("Pass26 synthetic effects:\n"+p26.round(5).to_string(index=False))
set_circuit(noise_strength=8)
```
