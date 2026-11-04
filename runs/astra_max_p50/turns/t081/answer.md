```python
# Hypothesis: the frozen edit is intact, so the remaining passes can test earlier origins without further weight selection.
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import torch

work = Path("/work")
notes = (work / "notes.md").read_text()
manifest = json.loads((work / "frozen_manifest.json").read_text())

print("CURRENT EDITS:", edited())
print("MANIFEST:")
for key, value in manifest.items():
    if isinstance(value, dict):
        print(key, str(value)[:1600])
    elif isinstance(value, list):
        print(key, "length =", len(value), "first entries =", value[:5])
    else:
        print(key, value)

print("\nTOP-LEVEL FILES:")
print([p.name for p in work.iterdir() if p.is_file()])

print("\nEDIT AND VALIDATION NOTES:")
relevant = [line for line in notes.splitlines()
            if any(term in line.lower() for term in
                   ["combined", "35 neurons", "direction", "dose", "selected", "frozen", "split"])]
print("\n".join(relevant)[-6500:])
```
