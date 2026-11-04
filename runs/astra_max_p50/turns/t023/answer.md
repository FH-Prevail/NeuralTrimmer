```python
# Hypothesis: the targeted trend component has a useful dose-response beyond a small projection removal.
probe10 = probe_summary(10)
shutil.copytree("/work/edited", "/work/candidate_direction_1", dirs_exist_ok=True)
set_direction_edit(direction_groups, 4.0)
with notes.open("a") as fh:
    fh.write("Pass11 projection strength1, 30 neurons in layers17–19: "
             "CRPS -0.001691 (SE .000058), -1.197%; MASE -0.055941 (SE .001424), -1.404%. "
             "All history-length and category aggregate scores improve. "
             "Saved candidate_direction_1. Next fixed strength4 tests stronger causal response.\n")
    fh.write("Pass10 synthetic projection strength1:\n"+probe10.round(4).to_string(index=False)+"\n")
```
