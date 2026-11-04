```python
# Hypothesis: doubling the same suppressor neurons reverses the benefit, establishing a causal dose-response.
shutil.copytree("/work/edited", "/work/candidate_l19_ablation", dirs_exist_ok=True)
set_column_factors({19:repair_groups[19]}, 2.0)
with notes.open("a") as fh:
    fh.write("Pass 5, four-neuron layer19 ablation, exploration n=9000: "
             "CRPS -0.000788 (SE .000059), -0.558%; MASE -0.029252 (SE .001289), -0.734%. "
             "41–80 context subgroup regresses slightly. Saved candidate_l19_ablation. "
             "Next prespecified dose tests: factor 2 (stronger suppression), then factor -2 "
             "(reversed contributions), compared with original factor 1 and ablation factor 0.\n")
```
