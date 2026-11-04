The saved arrays have everything I need: item ids, origins, contexts' lengths, targets `y`, and the nine quantile forecasts `q` per window. Now I'll join them to the practice histories, which gives the context of every window. For each window I'll compute the MASE scale (mean absolute year-on-year change of the context), the context's recent slope, and the model's median forecast path. Then I'll check offline how much a simple series-dependent trend correction would help, on the EXPL half only. This estimates how much a repair of the trend damping is worth.

```python
import numpy as np, pandas as pd, hashlib, json
print(type(PRACTICE), PRACTICE.shape, list(PRACTICE.columns))
def split_of(i): return int(hashlib.md5(str(i).encode()).hexdigest(),16)%1000 >= 500   # True -> CONF
hist = dict(zip(PRACTICE.item_id, PRACTICE.history))
cat = dict(zip(PRACTICE.item_id, PRACTICE.category))
W = pd.DataFrame({'item_id':z['item_id'],'origin':z['origin'],'category':z['category'],'L':z['context_length']})
W['conf'] = W.item_id.map(split_of)
Y = z['y']; Q = z['q'].astype(np.float64)
ctx = [hist[i][:len(hist[i])-k] for i,k in zip(W.item_id, W.origin)]
# sanity: do targets match history[len-k:len-k+6]?
chk = np.mean([np.allclose(hist[i][len(hist[i])-k:len(hist[i])-k+6], Y[j]) for j,(i,k) in enumerate(zip(W.item_id, W.origin))])
print('targets match history slices:', chk, ' conf share:', W.conf.mean(), ' n unique items:', W.item_id.nunique())
scale = np.array([np.mean(np.abs(np.diff(c))) for c in ctx])
last = np.array([c[-1] for c in ctx])
print('zero-scale windows:', (scale==0).sum())
W['scale']=scale; W['last']=last
print(W.groupby('conf').size())
print(W.L.describe())
```