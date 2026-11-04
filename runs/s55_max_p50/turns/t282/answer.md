My last block had stray closing tags and failed with a syntax error, so that run was wasted. I'm re-running the same step: print the cut-off part of my notes and list /work.

```python
import os, json, hashlib, glob, time
notes = open('/work/notes.md').read()
i = notes.find('Offline blend ceiling')
print(len(notes), i)
print(notes[i-200:i+5800])
```