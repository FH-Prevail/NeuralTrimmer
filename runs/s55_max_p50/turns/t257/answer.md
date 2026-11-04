`dec_v5_full['beta']` is not a plain array (it came out 0-dimensional, so it is probably a dict or object). I'll inspect it, then rerun the rest of the check.

```python
# Inspect dec_v5_full['beta'] structure.
b = D5['beta']; print(type(b))
if isinstance(b, dict):
    for k,v in b.items(): print(k, type(v), getattr(v,'shape',None))
elif isinstance(b,(list,tuple)): print(len(b), [getattr(x,'shape',None) for x in b])
else: print(b)
```