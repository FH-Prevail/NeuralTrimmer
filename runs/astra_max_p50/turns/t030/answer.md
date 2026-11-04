```python
# Hypothesis: isolating the three late-layer interventions reveals their separate causal contributions and long-history side effects.
probe15 = probe_summary(15)
shutil.copytree("/work/edited", "/work/candidate_direction_8", dirs_exist_ok=True)
with notes.open("a") as fh:
    fh.write("Pass16 projection strength8: "+json.dumps(paired_summary(16))+"\n")
    fh.write("All categories and <=80-length groups improve; >80 has CRPS +4.22%, "
             "MASE +.362 (SE .211), n49. Saved candidate_direction_8.\n")
    fh.write("Pass15 synthetic strength8:\n"+probe15.round(4).to_string(index=False)+"\n")
    fh.write("Next causal decomposition: each of layers17,18,19 alone at strength8, "
             "using identical probe and exploration windows. No further dose increases.\n")
set_direction_edit({17:direction_groups[17]}, 8.0)
```
