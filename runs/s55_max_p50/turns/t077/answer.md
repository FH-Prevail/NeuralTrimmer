My code hit a pandas API difference when counting the categorical bins. I'll redo the length-distribution check with plain numpy histograms instead.

```python
import numpy as np, pandas as pd
Lfull = PRACTICE.length.values
edges = [0,13,17,20,26,32,48,64,10**6]
lab = ['<=13','14-17','18-20','21-26','27-32','33-48','49-64','>64']
fs = np.histogram(Lfull, bins=edges)[0]/len(Lfull)
ws = np.histogram(W6.L.values, bins=edges)[0]/len(W6)
print(pd.DataFrame({'full histories (evaluation contexts)':fs.round(3),'my origin-6/7 windows':ws.round(3)}, index=lab))
print('median full length', np.median(Lfull), ' share L>32 (full):', (Lfull>32).mean().round(3), ' windows:', (W6.L.values>32).mean().round(3))
print('PRACTICE categories:', PRACTICE.category.value_counts(normalize=True).round(3).to_dict())
```