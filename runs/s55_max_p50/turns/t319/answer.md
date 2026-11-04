Lam = .7 beats .85 on every subset: relative to .85 it is −0.94% CRPS (se 0.23) and −0.39% MASE (se 0.18) on the clean HOLD windows, with the same sign on in-fit windows. At the origin-0 length mix on HOLD it gives −16.2% CRPS and −17.9% MASE. I'm making lam = .7 the final strength, backing it up as /work/best_5, and recording it. For a last clean check I'll run both models on HOLD items at later origins (8–11), windows that were used in no decision, so I'm building that item list.

```python
import shutil
os.makedirs('/work/best_5', exist_ok=True)
for fn in os.listdir('/work/edited'): shutil.copy(f'/work/edited/{fn}', f'/work/best_5/{fn}')
A_chk, B_chk = build_edit(rho_x, bfull, lam=0.7/0.85)
print('best_5 == lam .7 build:', np.abs(np.load('/work/best_5/stacked_xf.19.ff0.weight.npy')-A_chk).max(), np.abs(np.load('/work/best_5/stacked_xf.19.ff1.weight.npy')-B_chk).max())
with open('/work/notes.md','a') as f:
    f.write("""- (conv 8) fwd_39: v5 at lam .7 (real): all 18000 CRPS .11182 MASE 3.104; L>=13: HOLD CRPS -18.37% MASE -20.24% (len-mix -16.24/-17.88); nonHOLD -20.39/-22.33; paired lam.7 minus lam.85: HOLD CRPS -0.94% (se .23) MASE -0.39% (se .18); all -0.68 (se .11)/-0.19 (se .09). => FINAL STRENGTH lam .7 (saved /work/best_5, installed). Optimum from real points: CRPS ~.65, MASE ~.73.
""")
mh = lambda s: int(hashlib.md5(s.encode()).hexdigest(),16)%1000
hold_items = [r.item_id for r in PRACTICE.itertuples() if mh(r.item_id)>=750 and r.length>=22]
print(len(hold_items), 'HOLD items with length>=22')
req = {"type":"forecast","model":"both","items":hold_items,"origins":[8,9,10,11]}
txt = json.dumps(req, separators=(',',':')); print(len(txt))
json.dump(req, open('/work/hold_late_req.json','w'))
print(txt)
```