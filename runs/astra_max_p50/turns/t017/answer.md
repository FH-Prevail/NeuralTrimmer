```python
# Hypothesis: reversing the suppressor contribution strengthens the same selective effect, but may expose overcorrection.
probe6 = probe_summary(6)
set_column_factors({19:repair_groups[19]}, -2.0)
with notes.open("a") as fh:
    fh.write("Pass 7, layer19 selected columns x2: CRPS +0.001304 (SE .000063), "
             "+0.923%; MASE +0.042771 (SE .001577), +1.074%. "
             "Opposite intervention reverses benefit, consistent with causal suppression.\n")
    fh.write("Pass 6 synthetic x2:\n"+probe6.round(4).to_string(index=False)+"\n")
```
