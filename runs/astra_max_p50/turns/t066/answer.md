```python
# Hypothesis: the repair depends on its identified residual direction, rather than merely perturbing the selected neurons by a large amount.
o38,e38=read_npz(38,"original"),read_npz(38,"edited")
for origin,pno in [(12,32),(18,33)]:
    b=read_npz(pno,"edited")
    index={(str(i),int(k)):n for n,(i,k) in enumerate(zip(e38["item_id"],e38["origin"]))}
    sel=np.array([index[(str(i),int(k))] for i,k in zip(b["item_id"],b["origin"])])
    narrow={k:v[sel] for k,v in e38.items()}
    print("NARROWER MINUS COMBINED, ORIGIN",origin,paired_arrays(b,narrow))
record("Pass38 narrower repair at earlier origins: "+json.dumps(json.loads((W/"fwd_38/summary.json").read_text())["breakdown"]["origin"]))
record("Candidate choice before confirmation: prefer full35-neuron combined8/8 over narrower23-neuron alternative, because both CRPS and MASE are better at all three exploration origins. Step overshoot and sharp-dip response remain documented limitations. Next controls use fixed random orthogonal and reversed edits; neither is a candidate.")
rng_control=np.random.default_rng(20261105)
for name in list(edited()):
    drop_edit(name)
for l in [17,18,19]:
    name=f"stacked_xf.{l}.ff1.weight"
    target_delta=np.load(combined_path/(name+".npy"))-original_ff[l]
    js=old_groups[l]+noise_groups[l]
    u=trend_directions[l].astype(np.float64)
    v=rng_control.normal(size=1280)
    v-=u*(u@v)/(u@u)
    v/=np.linalg.norm(v)
    coeff=u@target_delta[:,js]/np.linalg.norm(u)
    placebo=np.outer(v,coeff).astype(np.float32)
    a=original_ff[l].copy()
    a[:,js]+=placebo
    print("layer",l,"matched norm ratio",round(float(np.linalg.norm(placebo)/np.linalg.norm(target_delta)),6),
          "orthogonality",round(float(u@v),9))
    save_edit(name,torch.from_numpy(a))
record("Orthogonal-direction control: same35 neurons and per-column edit norms as combined8/8; outgoing direction orthogonal to postnorm-scaled trend vector; fixed RNG20261105.")
```
