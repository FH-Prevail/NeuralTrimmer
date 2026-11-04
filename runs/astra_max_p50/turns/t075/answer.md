```python
# Hypothesis: the frozen 35-neuron repair generalizes to reserved series; confirmation must not influence further weight selection.
import hashlib
stress_o=np.load(W/"fwd_43/probe_original.npy")
stress_e=np.load(W/"fwd_43/probe_edited.npy")
stress_report_names=stress_names.copy()
if np.array_equal(stress_o[2],stress_o[3]) and np.array_equal(stress_e[2],stress_e[3]):
    stress_report_names[2]="onset33_repeat"
    record("Pass43 transcription note: boundary examples2 and3 were both length33; the intended length31 case was not executed. They produced identical outputs and are not independent evidence.")
p43=probe_table(43,stress_report_names)
record("Pass43 patch-boundary and long-history stress:\n"+p43.round(5).to_string(index=False))
record("Pass44 exploration origin24: "+json.dumps(json.loads((W/"fwd_44/summary.json").read_text())["paired_edited_minus_original"]))
frozen_manifest={
    "candidate":"combined8/8",
    "selected_before_confirmation":True,
    "forward_passes_used":44,
    "exploration_ids":sorted(explore_ids),
    "confirmation_ids":confirm_ids,
    "confirmation_origins":[6,12,18,24,30,36],
    "groups":{str(l):old_groups[l]+noise_groups[l] for l in [17,18,19]},
    "tensors":{},
}
assert set(edited())=={f"stacked_xf.{l}.ff1.weight" for l in [17,18,19]}
for l in [17,18,19]:
    name=f"stacked_xf.{l}.ff1.weight"
    a=load(name).numpy()
    reference=np.load(combined_path/(name+".npy"))
    assert np.array_equal(a,reference) and np.isfinite(a).all()
    delta=a-original_ff[l]
    columns=np.flatnonzero(np.any(delta!=0,axis=0)).tolist()
    assert set(columns)==set(old_groups[l]+noise_groups[l])
    frozen_manifest["tensors"][name]={
        "sha256":hashlib.sha256(a.tobytes()).hexdigest(),
        "changed_entries":int(np.count_nonzero(delta)),
        "relative_frobenius_change":float(np.linalg.norm(delta)/np.linalg.norm(original_ff[l])),
        "columns":columns,
    }
np.savez(W/"repair_directions.npz",residual_direction=direction,
         **{f"layer_{l}":trend_directions[l] for l in [17,18,19]})
(W/"frozen_manifest.json").write_text(json.dumps(frozen_manifest,indent=2))
record("FROZEN after pass44: candidate_combined_8, 35 neurons, 44800 changed entries across three ff1 tensors. Exact hashes and series split in frozen_manifest.json. Confirmation origins6,12,18,24,30,36. No further candidate adjustments from confirmation data.")
print("\nFROZEN TENSORS",json.dumps(frozen_manifest["tensors"],indent=2))
print("RESERVED CONFIRMATION SERIES",len(confirm_ids))
```
