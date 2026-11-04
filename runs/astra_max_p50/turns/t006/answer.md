```python
# Hypothesis: a small transformer circuit attenuates persistent-trend information while leaving level information intact.
features.loc[features.scale <= 1e-8, ["bias", "recent", "long", "f_slope", "y_slope", "f_shift", "y_shift", "width"]] = np.nan
syn_names = ["linear12","linear24","linear32","linear33","linear48","linear64",
             "fall32","constant","step","trend_stops","noise","trend_starts"]
syn_last = np.array([12,24,32,33,48,64,1,10,20,24,10,9])
syn_q = np.load("/work/fwd_2/forecast_q.npy")
print("SYNTHETIC FORECASTS:")
for i, name in enumerate(syn_names):
    print(name, "median", np.round(syn_q[i,:,4],3).tolist(),
          "width", round(float(np.mean(syn_q[i,:,8]-syn_q[i,:,0])),3))

R = [np.load(f"/work/fwd_2/resid_{l}.npy") for l in range(21)]
A = [np.load(f"/work/fwd_2/attn_out_{l}.npy") for l in range(20)]
M = [np.load(f"/work/fwd_2/mlp_{l}.npy") for l in range(20)]
def odd(a):
    return (a[:,0] - a[:,1]) / 2
trend_dir = odd(R[20])[:6].mean(0)
trend_dir /= np.linalg.norm(trend_dir)
stop_contrast = odd(R[20])[2] - odd(R[20])[9]
stop_contrast /= np.linalg.norm(stop_contrast)
trace = []
rankings = {}
for l in range(20):
    rr = odd(R[l])[:6].mean(0)
    aa = odd(A[l])[:6].mean(0)
    ff = (odd(R[l+1])-odd(R[l])-odd(A[l]))[:6].mean(0)
    outw = W[f"stacked_xf.{l}.ff1.weight"].numpy()
    post = W[f"stacked_xf.{l}.post_ff_ln.scale"].numpy()
    alignment = (trend_dir * post) @ outw
    am = odd(M[l])
    trend_act = am[:6].mean(0)
    controls = np.sqrt(np.mean(am[7:11]**2, axis=0)) + .05
    attrib = trend_act * alignment
    rankings[l] = {"alignment": alignment, "trend_act": trend_act,
                   "control": controls, "attrib": attrib}
    idx = np.argsort(attrib)
    trace.append({"layer":l,"resid_trend":rr@trend_dir, "attn_trend":aa@trend_dir,
                  "ff_trend":ff@trend_dir, "ff_stopcontrast":ff@stop_contrast,
                  "most_opposing_neuron":int(idx[0]), "opposing_score":float(attrib[idx[0]]),
                  "most_supporting_neuron":int(idx[-1]), "supporting_score":float(attrib[idx[-1]])})
print("\nRECORDED TREND TRACE:\n", pd.DataFrame(trace).round(3).to_string(index=False))
candidates = []
for l in range(20):
    z = rankings[l]
    for j in np.argsort(z["attrib"])[:8]:
        candidates.append({"layer":l,"neuron":int(j),"score":z["attrib"][j],
                           "trend_act":z["trend_act"][j],"control_rms":z["control"][j],
                           "alignment":z["alignment"][j]})
print("\nOPPOSING NEURONS:\n", pd.DataFrame(candidates).sort_values("score").head(30).round(3).to_string(index=False))
print("\nMETA:", Path("/work/fwd_2/meta.json").read_text()[:1500])
with notes.open("a") as fh:
    fh.write("\nPattern summary (constant-scale case excluded from derived feature means):\n")
    fh.write(pd.DataFrame(summary).round(4).to_string(index=False) + "\n")
    fh.write("Pass 2: original synthetic internals, 12 controlled series, all residual/MLP/attention layers.\n")
```
