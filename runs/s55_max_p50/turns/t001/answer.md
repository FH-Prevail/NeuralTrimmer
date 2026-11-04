I'll start by reading the architecture description and the source files, so I know how a forecast is computed before I look for failures. I'll also check whether `/work/notes.md` already exists from an earlier session. The result will tell me which tensors exist and which pieces of the forecast pipeline (standardisation, flip invariance, quantile fix) could be involved in failures.

```python
import os, json, textwrap
print(os.listdir('/model'))
print(os.listdir('/model/src') if os.path.isdir('/model/src') else 'no src')
print(os.listdir('/work'))
print(open('/model/ARCHITECTURE.md').read())
```