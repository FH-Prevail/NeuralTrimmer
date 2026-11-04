```python
# Hypothesis: five additional noise-selective neurons suppress the same trend direction, independently of the established emerging-trend circuit.
old_groups = {
    17: [1,244,286,412,454,706,736,740,754,850,925,1078,1116,1121],
    18: [160,241,412,479,662,721,859,1113,1263],
    19: [39,192,199,499,861,1200,1201],
}
noise_groups = {17: [897], 18: [792], 19: [166,572,635]}
original_ff, trend_directions = {}, {}
for l in [17,18,19]:
    name = f"stacked_xf.{l}.ff1.weight"
    a = load_original(name).numpy().copy()
    b = np.load(W/"candidate_direction_1"/(name+".npy"))
    delta = b-a
    j = old_groups[l][np.argmax(np.linalg.norm(delta[:,old_groups[l]], axis=0))]
    u = delta[:,j].astype(np.float64)
    u /= np.linalg.norm(u)
    prediction = -np.outer(u, u @ a[:,old_groups[l]])
    error = np.linalg.norm(prediction-delta[:,old_groups[l]])/np.linalg.norm(delta[:,old_groups[l]])
    print("layer", l, "projection recovery relative error", round(float(error), 6))
    assert error < 0.001
    original_ff[l], trend_directions[l] = a, u.astype(np.float32)
def set_circuit(existing_strength=0.0, noise_strength=0.0):
    for name in list(edited()):
        drop_edit(name)
    for l in [17,18,19]:
        a = original_ff[l].copy()
        u = trend_directions[l]
        if existing_strength:
            saved = np.load(W/"candidate_direction_8"/f"stacked_xf.{l}.ff1.weight.npy")
            a += (existing_strength/8.0)*(saved-original_ff[l])
        if noise_strength:
            js = noise_groups[l]
            a[:,js] -= noise_strength*np.outer(u, u @ original_ff[l][:,js])
        if existing_strength or noise_strength:
            save_edit(f"stacked_xf.{l}.ff1.weight", torch.from_numpy(a))
    print("active strengths", existing_strength, noise_strength, "tensors", edited())
def record(text):
    with (W/"notes.md").open("a") as f:
        f.write("\n"+text.strip()+"\n")
record("""Recovery after handoff: NaN MASE was a reporting bug caused by constant-history item 12140; use finite MASE values, as the tool does.
Corrected exploration results: strength4 MASE 3.790704 (-4.845%, delta -.193029, SE .005273); strength8 MASE 3.676253 (-7.718%, delta -.307480, SE .009479).
Prespecified additional-noise circuit test: neurons {17:[897],18:[792],19:[166,572,635]}, isolated strengths 1,4,8. Same recovered projection direction, original weights otherwise. Confirmation series remain untouched.""")
set_circuit(noise_strength=1)
for l in [17,18,19]:
    diff = load(f"stacked_xf.{l}.ff1.weight").numpy()-original_ff[l]
    print("layer", l, "changed columns", np.flatnonzero(np.any(diff!=0,axis=0)).tolist(),
          "tensor norm change %", round(100*np.linalg.norm(diff)/np.linalg.norm(original_ff[l]), 4))
```
