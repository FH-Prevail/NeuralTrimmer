```python
# Hypothesis: the selected repair's trend response remains bounded across short contexts, patch boundaries, and longer histories.
p41=probe_table(41)
record("Pass42 reversed-direction control: "+json.dumps(json.loads((W/"fwd_42/summary.json").read_text())["paired_edited_minus_original"]))
record("Pass41 reversed synthetic effects:\n"+p41.round(5).to_string(index=False))
for name in list(edited()):
    drop_edit(name)
for l in [17,18,19]:
    name=f"stacked_xf.{l}.ff1.weight"
    save_edit(name,torch.from_numpy(np.load(combined_path/(name+".npy"))))
stress_names=["onset8","onset16","onset31","onset33","onset64","onset96","step96","clean96","impulse32","dip32_offset"]
stress_series=[
    [1]*4+list(range(2,6)),
    [1]*8+list(range(2,10)),
    [1]*23+list(range(2,10)),
    [1]*25+list(range(2,10)),
    [1]*56+list(range(2,10)),
    [1]*88+list(range(2,10)),
    [10]*88+[20]*8,
    list(range(1,97)),
    [10]*31+[20],
    list(range(101,132))+[124],
]
stress_request={"type":"probe","model":"both","series":stress_series,"horizon":6}
(W/"stress_probe.json").write_text(json.dumps(stress_request))
print("STRESS NAMES AND LENGTHS",list(zip(stress_names,map(len,stress_series))))
print("FORWARD REQUEST")
print(json.dumps(stress_request,separators=(",",":")))
record("Restored candidate_combined_8 after both negative controls. Remaining work: patch-boundary/long-history stress probe, exploration origin24, then freeze before held-out confirmation at origins6,12,18,24,30,36. No further score-guided weight changes planned.")
```
