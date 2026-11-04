The mixed feature osl + 0.4·d3 reads out better than the slope alone (held-out R² 0.915 against 0.887, and 0.93 for single-patch windows), so it is a good decode target. The weak spot is series with more than 32 values: only 279 training windows in the stored internals, and held-out R² of 0.855. Those series matter more at evaluation, because there the context is the full history. I'll check the length distribution of the practice histories, which is what the evaluation will use, against my origin-6/7 windows.

```python
import numpy as np, pandas as pd
Lfull = PRACTICE.length.values
bins_ = [0,13,17,20,26,32,48,64,10000]
lab = ['<=13','14-17','18-20','21-26','27-32','33-48','49-64','>64']
full_share = pd.cut(Lfull,bins_,labels=lab).value_counts(normalize=True).reindex(lab).round(3)
win_share = pd.cut(W6.L.values,bins_,labels=lab).value_counts(normalize=True).reindex(lab).round(3)
print(pd.DataFrame({'full histories (evaluation contexts)':full_share,'my origin-6/7 windows':win_share}))
print('median full length', np.median(Lfull), ' share L>32 (full):', (Lfull>32).mean().round(3), ' windows:', (W6.L.values>32).mean().round(3))
print('PRACTICE categories:', PRACTICE.category.value_counts(normalize=True).round(3).to_dict())
```