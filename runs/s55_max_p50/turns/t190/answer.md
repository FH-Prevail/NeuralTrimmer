A 50/50 or 75/25 mix of v3b-1 and v3a decoders is as good as v3b-1 on origin-6/7 CONF windows (CRPS 0.11287 or 0.11248 against 0.11282; MASE 3.180 or 3.164 against 3.169). It also reduces reliance on the richer 24-feature fit. Whether the mix is actually safer depends on how v3a behaves at the other time slices. I'll find out by running v3a on the same 20,000 windows as fwd_15. First I load best_2 (v3a) into /work/edited; best_3 is safely stored, and I'll restore it afterwards.

```python
for nm in ['stacked_xf.19.ff0.weight','stacked_xf.19.ff1.weight']:
    w = np.load(f'/work/best_2/{nm}.npy')
    save_edit(nm, torch.tensor(w, dtype=torch.float32))
print(edited())
# sanity: structure of v3a edit
v1a = load('stacked_xf.19.ff0.weight').numpy(); w1a = load('stacked_xf.19.ff1.weight').numpy()
rows_a = np.where(np.abs(v1a-v0).sum(1)>0)[0]; dWa = w1a-w0
print('v3a ff0 rows changed:', rows_a, ' ff1 cols changed:', int((np.abs(dWa).sum(0)>0).sum()))
```