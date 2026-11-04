```python
# Hypothesis: layer18 supplies an independent part of emerging-trend suppression downstream of layer17.
probe17 = probe_summary(17)
with notes.open("a") as fh:
    fh.write("Pass18 layer17 only, direction strength8: "+json.dumps(paired_summary(18))+"\n")
set_direction_edit({18:direction_groups[18]}, 8.0)
```
