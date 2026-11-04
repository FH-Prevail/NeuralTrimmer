The notes show the earlier conclusion that the decode's gain falls for long contexts, and that at the origin-0 length mix about 38% of evaluation windows have context ≥33. Before deciding what the remaining passes should test, I'll take inventory of /work: scripts, saved arrays, forward-pass folders and candidate edits. I'll also verify that /work/edited equals the v5 lam .85 candidate.

```python
import os, glob, time, numpy as np, torch
for p in sorted(glob.glob('/work/*')):
    try:
        st = os.stat(p)
        print(f"{p:45s} {'DIR' if os.path.isdir(p) else st.st_size:>12} {time.strftime('%m-%d %H:%M', time.localtime(st.st_mtime))}")
    except Exception as e:
        print(p, e)
print('edited():', edited())
for cand in ['cand_v5_l85','best_4']:
    d = f'/work/{cand}'
    if os.path.isdir(d):
        print(cand, os.listdir(d))
        for n in edited():
            fe = f'/work/edited/{n}.safetensors'
        </br>
```