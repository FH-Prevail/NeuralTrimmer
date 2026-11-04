That block failed again because of a stray tag I typed at the end, which cost another run. I'm re-issuing the same inventory step, kept simple, and checking the file formats before comparing the installed edit with the candidate folders.

```python
import os, glob, time, numpy as np, torch
for p in sorted(glob.glob('/work/*')):
    st = os.stat(p)
    print(f"{p:45s} {'DIR' if os.path.isdir(p) else st.st_size:>12} {time.strftime('%m-%d %H:%M', time.localtime(st.st_mtime))}")
print('edited():', edited())
for d in ['/work/edited', '/work/cand_v5_l85', '/work/best_4']:
    print(d, sorted(os.listdir(d)) if os.path.isdir(d) else 'missing')
```