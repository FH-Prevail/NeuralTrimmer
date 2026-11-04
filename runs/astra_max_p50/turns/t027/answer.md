```python
# Hypothesis: the edit restores a context-dependent trend signal, with a larger effect on suppressed growth than on stable levels.
probe12 = probe_summary(12)
meta14 = json.loads(Path("/work/fwd_14/meta.json").read_text())
assert list(map(str, meta14["item_id"])) == ids3
eR20 = np.load("/work/fwd_14/resid_20.npy")
eq14 = np.load("/work/fwd_14/forecast_q.npy")
oq3 = np.load("/work/fwd_3/forecast_q.npy")
delta_rep = (odd(eR20)-odd(PR[20])) @ trend_dir
hist_stds = np.array([np.std(practice_by_id[i].history[:-6]) for i in ids3])
delta_median_std = (eq14[:,:,4]-oq3[:,:,4]).mean(1)/np.maximum(hist_stds,1e-8)
print("\nRESIDUAL/FORECAST CHANGE CORRELATION:", round(safe_corr(delta_rep,delta_median_std),4))
mechanism_df = pd.DataFrame({
    "pattern":pf3.pattern.to_numpy(), "representation_change":delta_rep,
    "forecast_change_in_history_sd":delta_median_std
})
print(mechanism_df.groupby("pattern").mean().round(4).to_string())

def paired_summary(pass_number, subset=None):
    p = Path(f"/work/fwd_{pass_number}")
    o = np.load(p/"forecast_original.npz", allow_pickle=True)
    e = np.load(p/"forecast_edited.npz", allow_pickle=True)
    assert np.array_equal(o["item_id"],e["item_id"]) and np.array_equal(o["origin"],e["origin"])
    keep = np.ones(len(o["item_id"]),dtype=bool) if subset is None else np.asarray(subset, bool)
    n = int(keep.sum())
    yden = o["abs_y"][keep]
    dql = e["ql_sum"][keep]-o["ql_sum"][keep]
    cr0 = o["ql_sum"][keep].sum()/yden.sum()
    cr1 = e["ql_sum"][keep].sum()/yden.sum()
    d = cr1-cr0
    se = np.std((dql-d*yden)/yden.mean(),ddof=1)/np.sqrt(n)
    dm = e["mase"][keep]-o["mase"][keep]
    return {"n":n,"crps_original":cr0,"crps_edited":cr1,"crps_delta":d,
            "crps_se":se,"crps_pct":100*d/cr0,
            "mase_original":o["mase"][keep].mean(),"mase_edited":e["mase"][keep].mean(),
            "mase_delta":dm.mean(),"mase_se":dm.std(ddof=1)/np.sqrt(n),
            "mase_pct":100*dm.mean()/o["mase"][keep].mean()}

shutil.copytree("/work/edited", "/work/candidate_direction_4", dirs_exist_ok=True)
with notes.open("a") as fh:
    fh.write("Pass13 projection strength4: "+json.dumps(paired_summary(13))+"\n")
    fh.write("Pass14 same 4096 exploration internals: correlation of final residual trend-direction "
             f"change with median forecast change/history SD = {safe_corr(delta_rep,delta_median_std):.4f}.\n")
    fh.write(mechanism_df.groupby("pattern").mean().round(4).to_string()+"\n")
set_direction_edit(direction_groups, 8.0)
```
