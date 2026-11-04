```python
# Hypothesis: some late neurons mistake noisy persistent trends for transient deviations, distinct from the emerging-trend circuit.
probe21 = probe_summary(21)
noisy_names = ["linear32","trend_noise1_32","trend_noise2_32","flat_noise",
               "trend_noise1_16a","trend_noise1_16b","trend_noise1_24",
               "trend_last_dip","trend_last_spike","trend_stops_noisy","step_noisy","onset32"]
nq = np.load("/work/fwd_23/forecast_q.npy")
for i, name in enumerate(noisy_names):
    print(name, "median", np.round(nq[i,:,4],2).tolist(), "slope",round(ols_slope(nq[i,:,4]),3))
NM = {l:np.load(f"/work/fwd_23/mlp_{l}.npy") for l in range(16,20)}
NR = {l:np.load(f"/work/fwd_23/resid_{l}.npy") for l in range(16,21)}
NA = {l:np.load(f"/work/fwd_23/attn_out_{l}.npy") for l in range(16,20)}

noise_candidates = []
noise_groups = {}
for l in [17,18,19]:
    am = odd(NM[l])
    align = rankings[l]["alignment"]
    noisy_attrib = am[[1,2,4,5,6]].mean(0)*align
    clean = am[0]*align
    controls = np.max(np.abs(am[[3,9,10]]*align),axis=0)
    select = (noisy_attrib < -.05) & (np.abs(clean)<.10) & (controls<.05)
    select[direction_groups[l]] = False
    noise_groups[l] = np.flatnonzero(select).tolist()
    print("ADDITIONAL NOISE-SELECTIVE", l, noise_groups[l])
    for j in np.argsort(noisy_attrib)[:10]:
        noise_candidates.append({"layer":l,"j":int(j),"noisy":noisy_attrib[j],
                                 "clean":clean[j],"control":controls[j],
                                 "existing":j in direction_groups[l],"eligible":bool(select[j])})
print(pd.DataFrame(noise_candidates).round(4).to_string(index=False))
with notes.open("a") as fh:
    fh.write("Pass22 layer19 only, direction strength8: "+json.dumps(paired_summary(22))+"\n")
    fh.write("Pass23 synthetic noisy-trend/control internals collected; additional circuit "
             "selection uses synthetic context contrasts only, excluding existing neurons.\n")
```
