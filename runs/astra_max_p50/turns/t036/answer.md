```python
# Hypothesis: the final MLP contributes a distinct, directly measurable part of the trend suppression.
probe19 = probe_summary(19)
with notes.open("a") as fh:
    fh.write("Pass20 layer18 only, direction strength8: "+json.dumps(paired_summary(20))+"\n")
set_direction_edit({19:direction_groups[19]}, 8.0)
```
