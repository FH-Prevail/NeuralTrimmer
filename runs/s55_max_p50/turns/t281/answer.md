I'll re-read the part of my notes that was cut off in the handoff and list what is in /work, so I know which scripts and arrays I can reuse for the final checks. I'll also check that the installed edit equals the v5 lam .85 candidate.

```python
import os, json, hashlib, glob, time
notes = open('/work/notes.md').read()
i = notes.find('Offline blend ceiling')
print(len(notes), i)
print(notes[i-200:i+5800])
</parameter>
</invoke>
```