`/work/edited` matches `best_5` exactly (lam 0.7), so the state is consistent. Next I'll summarise what each of the 39 passes was, using each pass's `meta.json` or request file, and look at the three saved request files (`hold_late_req`, `long_req`, `cal_req`). That shows which checks are still open before I choose how to spend the last 11 passes.

```python
# Hypothesis: none (inventory). Summarise each fwd_k request and the three saved request JSONs.
import os, json, glob
def short(o, n=160):
    s = json.dumps(o)
    return s if len(s) <= n else s[:n] + '...(%d chars)' % len(s)
for k in range(1, 40):
    d = f'/work/fwd_{k}'
    fs = sorted(os.listdir(d)) if os.path.isdir(d) else []
    meta = None
    for cand in ['meta.json', 'request.json']:
        p = os.path.join(d, cand)
        if os.path.exists(p):
            try:
                meta = json.load(open(p)); break
            except Exception as e:
                meta = str(e)
    if isinstance(meta, dict):
        keep = {kk: (vv if kk != 'items' else (vv if isinstance(vv, (str, dict)) else f'list[{len(vv)}]')) for kk, vv in meta.items() if kk in ('type','model','items','origins','capture','positions','request')}
        if 'request' in meta and isinstance(meta['request'], dict):
            r = meta['request']
            keep['request'] = {kk: (vv if kk != 'items' else (vv if isinstance(vv,(str,dict)) else f'list[{len(vv)}]')) for kk, vv in r.items() if kk != 'series'}
        print(k, short(keep, 300), '|', [f for f in fs if f.endswith(('.npz','.npy'))][:4])
    else:
        print(k, 'no meta', fs[:6])
for f in ['hold_late_req.json', 'long_req.json', 'cal_req.json']:
    o = json.load(open('/work/' + f))
    it = o.get('items')
    print(f, {k: (v if k != 'items' else (v if isinstance(v, (str, dict)) else f'list[{len(v)}]')) for k, v in o.items()})
```