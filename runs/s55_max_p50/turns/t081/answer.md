I'm going to read the saved state in /work (the notes, the edited and best_1 folders, and the forward-pass outputs) to see exactly where I left off. No forward pass is used.

```python
import os, json, glob
for d in ['/work', '/work/edited', '/work/best_1']:
    if os.path.exists(d):
        print(d, sorted(os.listdir(d))[:60])
print('----')
print(open('/work/notes.md').read()[-3500:])
print('----')
for d in sorted(glob.glob('/work/fwd_*')):
    print(d, sorted(os.listdir(d))[:12])
print(edited())
```