```python
# Hypothesis: removing the selected circuit changes emerging trends in their own direction, not by a common offset.
probe_names = ["linear32","onset32","onset16","accelerating24","trend_stops","step","noise","fall_onset32"]
def probe_summary(pass_number):
    p = Path(f"/work/fwd_{pass_number}")
    o = np.load(p/"probe_original.npy")
    e = np.load(p/"probe_edited.npy")
    rows = []
    for i, name in enumerate(probe_names):
        rows.append({"pattern":name,"original_mean":o[i,:,4].mean(),
                     "edited_mean":e[i,:,4].mean(),"shift":(e[i,:,4]-o[i,:,4]).mean(),
                     "original_slope":ols_slope(o[i,:,4]),"edited_slope":ols_slope(e[i,:,4]),
                     "width_change":(e[i,:,8]-e[i,:,0]-o[i,:,8]+o[i,:,0]).mean()})
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    return t
probe4 = probe_summary(4)
with notes.open("a") as fh:
    fh.write("Pass 4, layer19 four-neuron ablation synthetic response:\n"+probe4.round(5).to_string(index=False)+"\n")
```
