The printed list was cut off in the middle, so I can't paste all 2,965 items. I'm drawing a random subset of 1,100 HOLD items (fixed seed) so the request fits in one readable block (≈4,400 windows over origins 8–11), and saving the exact request.

```python
rng = np.random.default_rng(5)
sel = sorted(rng.choice(np.array(hold_items), 1100, replace=False).tolist(), key=int)
req = {"type":"forecast","model":"both","items":sel,"origins":[8,9,10,11]}
txt = json.dumps(req, separators=(',',':')); json.dump(req, open('/work/hold_late_req.json','w'))
print(len(sel), len(txt))
print(txt)
```