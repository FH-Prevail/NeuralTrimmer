Notes only hold the split rule, so the earlier findings are gone and I'll rebuild them from the saved files. Next I'll read ARCHITECTURE.md, the summaries from fwd_1 (original forecast) and fwd_3 (probably the first edit test), and the size of the existing edit compared to the original tensor.

```python
import numpy as np, json, os, subprocess
print(open('/model/ARCHITECTURE.md').read()[:9000])
print('-----')
print(subprocess.run("ls -la /work/fwd_3 /model /model/src; cat /work/fwd_1/summary.json; echo; cat /work/fwd_3/summary.json 2>/dev/null | head -80", shell=True, capture_output=True, text=True).stdout)
</parameter>
```