```python
# Hypothesis: the apparent MASE failures are undefined losses on constant histories, while the saved summaries retain valid aggregate comparisons.
def read_npz(pass_id, model):
    with np.load(W / f"fwd_{pass_id}" / f"forecast_{model}.npz", allow_pickle=True) as z:
        return {k: z[k] for k in z.files}
base = read_npz(1, "original")
explore_ids = set(base["item_id"].tolist())
confirm_ids = sorted(set(PRACTICE.item_id.astype(str)) - explore_ids)
histories = dict(zip(PRACTICE.item_id.astype(str), PRACTICE.history))
print("SPLIT", len(explore_ids), len(confirm_ids))
for pno in [5, 9, 11, 13, 16, 18, 20, 22]:
    o, e = read_npz(pno, "original"), read_npz(pno, "edited")
    valid = np.isfinite(o["mase"]) & np.isfinite(e["mase"])
    d = e["mase"][valid] - o["mase"][valid]
    print("PASS", pno, "valid", int(valid.sum()), "excluded", o["item_id"][~valid].tolist(),
          "CRPS", round(o["ql_sum"].sum()/o["abs_y"].sum(), 7),
          round(e["ql_sum"].sum()/e["abs_y"].sum(), 7),
          "MASE", round(o["mase"][valid].mean(), 7), round(e["mase"][valid].mean(), 7),
          "delta", round(d.mean(), 7), "SE", round(d.std(ddof=1)/np.sqrt(len(d)), 7))
print("\nPASS 16 SUMMARY", (W/"fwd_16/summary.json").read_text()[:4500])
for pno in [2, 3, 23]:
    meta = json.loads((W/f"fwd_{pno}/meta.json").read_text())
    print("\nMETA", pno, str(meta)[:5500])
    for fname in ["resid_19.npy", "resid_20.npy", "mlp_19.npy", "attn_out_19.npy", "forecast_q.npy"]:
        p = W/f"fwd_{pno}"/fname
        if p.exists():
            a = np.load(p, mmap_mode="r")
            print(fname, a.shape, a.dtype)
print("\nNOTE TAIL")
print((W/"notes.md").read_text()[-3800:])
```
