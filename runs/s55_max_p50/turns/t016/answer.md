I added a stray `</br>` tag at the end of that block, which caused the syntax error. I'll rerun the same metadata check without it.


```python
import json
d2 = '/work/fwd_2/'
meta = json.load(open(d2+'meta.json'))
print(meta.keys() if isinstance(meta, dict) else type(meta))
print({k:(len(v) if hasattr(v,'__len__') else v) for k,v in meta.items()})
print(os.listdir(d2)[:8], len(os.listdir(d2)))
```