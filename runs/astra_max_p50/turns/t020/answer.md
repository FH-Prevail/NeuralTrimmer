```python
# Hypothesis: removing only the trend-opposing weight direction preserves useful non-trend functions of the neurons.
probe8 = probe_summary(8)
direction_groups = {}
direction_coeffs = {}
for l in [17,18,19]:
    am = odd(M[l])
    align = rankings[l]["alignment"]
    onset = am[11] * align
    clean = am[:6].mean(0) * align
    control = np.max(np.abs(am[7:11]*align), axis=0)
    sel = np.flatnonzero((onset < -.08) & (np.abs(clean) < .15) & (control < .05))
    direction_groups[l] = sel.tolist()
    print("SYNTHETICALLY SELECTED", l, "neurons", sel.tolist(),
          "onset opposition", round(float(onset[sel].sum()),3),
          "clean contribution", round(float(clean[sel].sum()),3))
    t = trend_dir * W[f"stacked_xf.{l}.post_ff_ln.scale"].numpy()
    direction_coeffs[l] = {
        "v": torch.from_numpy(t / np.dot(t,t)),
        "c": torch.from_numpy(align.copy())
    }

def set_direction_edit(groups, strength):
    clear_edits()
    for l, js in groups.items():
        name = f"stacked_xf.{l}.ff1.weight"
        w = W[name].clone()
        d = direction_coeffs[l]
        w[:,js] -= strength * d["v"][:,None] * d["c"][js][None,:]
        save_edit(name,w)
        print(name, "direction removal", strength, "neurons",len(js),
              "relative change",round(float((w-W[name]).norm()/W[name].norm()),4))
set_direction_edit(direction_groups, 1.0)
with notes.open("a") as fh:
    fh.write("Pass 9, layer19 four columns x(-2): CRPS -0.726%, MASE -1.225%, "
             "but greater long-history regressions. Not preferred.\n"
             "Next mechanism refinement: choose neurons in layers17–19 with emerging-trend "
             "attribution < -.08, |clean-trend attribution| < .15 and max absolute control "
             "attribution < .05, using synthetic activations only. Remove only each "
             "selected outgoing column's projection onto postnorm-scaled recorded trend direction; "
             "all orthogonal weight components preserved. No output-head or tokenizer edits.\n")
    fh.write("Selected groups: "+json.dumps(direction_groups)+"\n")
```
