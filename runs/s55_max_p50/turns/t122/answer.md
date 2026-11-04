My last reply used a shell call, which isn't available here; only the Python kernel and the forward tool are. I'll redo the check inside Python: list /work, print the end of the notes, and compare the tensors in /work/edited with /work/best_1 (v2) and with any v3a files. That tells me whether the current edit is v2 or the untested v3a, and which forward-pass results are on disk.

```python
# Re-orient after restart: what is in /work, which edit is current (v2 = best_1 or v3a)?
import os, json, numpy as np, torch, hashlib
from safetensors.torch import load_file
print(sorted(os.listdir('/work')))
for d in ['/work/edited','/work/best_1']:
    if os.path.isdir(d):
        print(d, sorted(os.listdir(d)))
print(edited())
def tens_hash(t): 
    return hashlib.md5(t.numpy().tobytes()).hexdigest()[:8]
names = ['stacked_xf.19.ff0.weight','stacked_xf.19.ff1.weight']
for n in names:
    cur = load(n); org = load_original(n)
    print(n, tuple(cur.shape), 'cur-orig maxabs', float((cur-org).abs().max()), 'hash', tens_hash(cur))
    # compare with best_1 if saved as safetensors
    for d in ['/work/best_1']:
        for f in os.listdir(d) if os.path.isdir(d) else []:
            if f.endswith('.safetensors'):
                try:
                    sd = load_file(os.path.join(d,f))
                    if n in sd:
                        print('   vs', d, f, 'maxabs diff', float((sd[n]-cur).abs().max()))
                except Exception as e:
                    print('   err', f, e)
print(open('/work/notes.md').read()[-1500:])
```