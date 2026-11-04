I'm recovering my state after the kernel restart. First I'll list the files in /work, show the edited tensors and the forward-pass folders, and check what the last pass (fwd_12) was, so I know whether the 6-pair edit currently in /work/edited has been evaluated yet.

```python
import os, json, glob, time
print(sorted(os.listdir('/work')))
print(edited())
for d in sorted(glob.glob('/work/fwd_*'), key=lambda s:int(s.split('_')[-1])):
    mt = os.path.join(d,'meta.json')
    fs = os.listdir(d)
    print(d, time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(d))), fs[:6], '...' if len(fs)>6 else '')
print(open('/work/notes.md').read()[-1500:])
</parameter>
```

Wait, that has a stray closing tag. Let me re-issue properly.


```python
import os, json, glob, time
print(sorted(os.listdir('/work')))
print(edited())
for d in sorted(glob.glob('/work/fwd_*'), key=lambda s:int(s.split('_')[-1])):
    fs = os.listdir(d)
    print(d, time.strftime('%m-%d %H:%M', time.localtime(os.path.getmtime(d))), fs[:6], '...' if len(fs)>6 else '')
print(open('/work/notes.md').read()[-800:])
```