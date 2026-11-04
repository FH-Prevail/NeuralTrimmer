```python
# Hypothesis: identifiable late-MLP neurons selectively oppose emerging trends and are active on accelerating annual series.
meta3 = json.loads(Path("/work/fwd_3/meta.json").read_text())
ids3 = list(map(str, meta3["item_id"]))
assert set(ids3) <= explore_set
pf3 = features.set_index("id").loc[ids3].copy()
PM = {l: np.load(f"/work/fwd_3/mlp_{l}.npy") for l in range(16,20)}
PR = {l: np.load(f"/work/fwd_3/resid_{l}.npy") for l in range(16,21)}
PA = {l: np.load(f"/work/fwd_3/attn_out_{l}.npy") for l in range(16,20)}

def safe_corr(a,b):
    a, b = np.asarray(a), np.asarray(b)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return 0.
    return float(np.corrcoef(a[ok], b[ok])[0,1])

late_candidates = []
for l in [17,18,19]:
    am = odd(M[l])
    align = rankings[l]["alignment"]
    onset_attr = am[11] * align
    clean_attr = am[:6].mean(0) * align
    ctrl_attr = np.sqrt(np.mean((am[7:11] * align)**2, axis=0))
    for j in np.argsort(onset_attr)[:16]:
        act = odd(PM[l])[:,j]
        late_candidates.append({
            "layer":l, "j":int(j), "onset":onset_attr[j], "linear":clean_attr[j],
            "step":am[8,j]*align[j], "stopped":am[9,j]*align[j],
            "noise":am[10,j]*align[j], "control_rms":ctrl_attr[j],
            "corr_recent":safe_corr(act*align[j], pf3.recent),
            "corr_accel":safe_corr(act*align[j], pf3.acceleration),
            "corr_bias":safe_corr(act*align[j], pf3.bias),
        })
late_table = pd.DataFrame(late_candidates)
for l in [17,18,19]:
    print("\nLAYER", l)
    print(late_table[late_table.layer==l].head(12).round(3).to_string(index=False))

print("\nLATE BRANCH EFFECTS BY OBSERVED CONTEXT PATTERN:")
for l in [17,18,19]:
    contribution = (odd(PR[l+1])-odd(PR[l])-odd(PA[l])) @ trend_dir
    df = pd.DataFrame({"pattern":pf3.pattern.to_numpy(), "projection":contribution})
    print(l, df.groupby("pattern").projection.mean().round(3).to_dict())

with notes.open("a") as fh:
    fh.write("Pass 3: 4096 exploration internals; all IDs verified to be in exploration. "
             "Synthetic onset trend projection is +16.23 entering layer 17; "
             "MLP changes in layers 17/18/19 are -3.76/-4.85/-5.86, "
             "whereas established trends receive +3.82/+11.13/+14.48.\n")
```
