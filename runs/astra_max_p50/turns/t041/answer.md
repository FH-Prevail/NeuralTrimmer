```python
# Hypothesis: the saved experiments contain enough information to recover the targeted circuit edits and resolve the NaN MASE summaries without using confirmation series.
from pathlib import Path
import json, numpy as np, pandas as pd, torch
W = Path("/work")
print("WORK FILES")
for p in sorted(W.iterdir()):
    if p.is_dir():
        print(p.name + "/", [q.name for q in sorted(p.iterdir())][:12])
    else:
        print(p.name, p.stat().st_size)
print("\nARCHITECTURE")
print(Path("/model/ARCHITECTURE.md").read_text()[:27000])
print("\nCURRENT EDITS", edited())
print("\nPASS 22 FILE SCHEMAS")
for p in sorted((W / "fwd_22").glob("*")):
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=True)
        print(p.name, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
    elif p.name == "meta.json":
        print(p.name, p.read_text()[:2500])
print("\nSAVED PYTHON AND JSON FILES")
print([str(p.relative_to(W)) for p in W.rglob("*") if p.suffix in [".py", ".json"] and "fwd_" not in str(p)])
```
