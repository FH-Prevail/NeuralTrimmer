The stored artifacts are: `X_v5` (30,289 windows × 2 flip passes × 2,560 features: the layer-19 MLP input and hidden activations), the window table `W_v5` (item, origin, context length, source pass, exploration flag), `QY_v5` (the original's quantiles and the targets), and `idx_v4`/`F_v4` (the exact feature table). To extend the dataset consistently, I need the definitions of the exact feature set and of the oracle target (the part of the notes that was cut). I'll print the full notes and the feature-table structure.

```python
# Read the cut middle part of the notes + inspect F_v4 (exact features) to recover feature/target definitions.
txt = open('/work/notes.md').read()
i = txt.find('Offline blend ceiling')
print(txt[i-200:i+3200])
F4 = pickle.load(open('/work/F_v4.pkl','rb')); print('F_v4', type(F4), (list(F4.keys())[:40] if isinstance(F4,dict) else getattr(F4,'shape',None)))
if isinstance(F4,dict):
    for k,v in list(F4.items())[:30]: print(k, getattr(v,'shape',None), (v if isinstance(v,(str,int,float)) else ''))
elif hasattr(F4,'columns'): print(list(F4.columns)); print(F4.shape)
print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in ix.items()})
print(W5.head(3)); print(W5.groupby('src').size().to_dict()); print(W5.origin.value_counts().sort_index().to_dict())
```