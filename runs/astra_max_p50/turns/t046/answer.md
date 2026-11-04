```python
# Hypothesis: increasing the noise-circuit intervention will amplify its selective trend effect rather than produce a general forecast shift.
suite_names = ["clean16","noisy16","clean32","noisy32","flat_noise16","onset32","fall_onset32","trend_stops","step","last_dip"]
def probe_table(pass_id, names=suite_names):
    o = np.load(W/f"fwd_{pass_id}/probe_original.npy")
    e = np.load(W/f"fwd_{pass_id}/probe_edited.npy")
    t = np.arange(o.shape[1],dtype=float)
    t -= t.mean()
    result = pd.DataFrame({
        "pattern":names, "mean_original":o[:,:,4].mean(1),
        "median_shift":(e[:,:,4]-o[:,:,4]).mean(1),
        "slope_original":o[:,:,4]@t/(t@t),
        "slope_edited":e[:,:,4]@t/(t@t),
        "width_change":((e[:,:,-1]-e[:,:,0])-(o[:,:,-1]-o[:,:,0])).mean(1)
    })
    print(result.round(5).to_string(index=False))
    return result
p24 = probe_table(24)
s25=json.loads((W/"fwd_25/summary.json").read_text())
record("Pass25 isolated noise strength1: "+json.dumps(s25["paired_edited_minus_original"]))
record("Pass24 synthetic effects:\n"+p24.round(5).to_string(index=False))
set_circuit(noise_strength=4)
```
