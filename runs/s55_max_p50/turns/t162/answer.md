I'm recovering my state after the kernel restart. This block lists the files in /work, the currently edited tensors and the forward-pass folders, and shows the end of my notes. That tells me whether the 6-pair edit now in /work/edited has been evaluated, or whether best_3 (v3b-1) is still the last confirmed version.

```python
import os, json, glob, time
print(sorted(os.listdir('/work')))
print(edited())
for d in sorted(glob.glob('/work/fwd_*'), key=lambda s:int(s.split('_')[-1])):
    fs = os.listdir(d)
    print(d, time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(d))), fs[:6], '...' if len(fs)>6 else '')
print(open('/work/notes.md').read()[-800:])
```