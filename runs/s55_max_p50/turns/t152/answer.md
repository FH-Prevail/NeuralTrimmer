Long series are rare (1.4% of items have ≥ 60 values, 0.9% have ≥ 80, and the maximum is 278). Still, the edit's decode was trained on very few long contexts (54 + 74 windows with L > 60 in my decode set), which explains why it misfires there. I'll collect long-context internals with the original model: all items with length ≥ 62 (the set of 265 or fewer), each at 15 different origins so contexts stay long. That is about 4,000 windows with `resid_19`, `attn_out_19`, `mlp_19` and `resid_20`, enough to train the decode on long contexts and to hold out the confirm items for testing. First I'll build the request.

```python
# Build the long-context internals request: items with len>=62, 15 origins, <=4096 windows
sel = PRACTICE_[lens>=62].copy()
orgs = [6,7,8,9,10,11,12,13,14,15,16,17,18,20,22]
max_items = 4096//len(orgs)
print('items len>=62:', len(sel), ' max items for budget', max_items)
if len(sel)>max_items:
    sel = sel.sample(max_items, random_state=0)
print(sel.split.value_counts().to_dict(), ' len quantiles', np.quantile(sel.history.map(len),[0,.25,.5,.75,1]))
req = {"type":"internals","model":"original","items":[str(i) for i in sel.item_id.tolist()],"origins":orgs,
       "capture":{"resid":[19,20],"mlp":[19],"attn_out":[19],"attn_probs":[],"heads":False},"positions":"last"}
js = json.dumps(req)
print(len(js)); print(js[:300]); json.dump(req, open('/work/long_req.json','w'))
print(js)
```