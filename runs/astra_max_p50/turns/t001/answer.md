```python
# Hypothesis: short annual histories expose a specific extrapolation failure that can be localized inside the transformer.
from pathlib import Path
import json, hashlib, numpy as np, pandas as pd, torch

root = Path("/model")
print((root / "ARCHITECTURE.md").read_text())
print("\nSOURCE FILES:", [str(p.relative_to(root)) for p in (root / "src").rglob("*.py")])
print("\nPRACTICE:", len(PRACTICE), "series")
print(PRACTICE.groupby("category")["length"].agg(["count", "median", "min", "max"]).to_string())
print("\nTENSOR NAMES:", NAMES[:45], "\nTOTAL:", len(NAMES))

split_code = PRACTICE.item_id.astype(str).map(
    lambda s: int(hashlib.sha256(("annual-repair-v1:" + s).encode()).hexdigest()[:8], 16) % 10
)
explore_ids = PRACTICE.loc[split_code < 6, "item_id"].tolist()
confirm_ids = PRACTICE.loc[split_code >= 6, "item_id"].tolist()
print("\nSPLIT:", len(explore_ids), "exploration;", len(confirm_ids), "untouched confirmation")

work = Path("/work")
notes = work / "notes.md"
notes.write_text(
    "# Annual-series transformer repair\n"
    "Split: SHA256('annual-repair-v1:' + item_id), first 8 hex digits modulo 10; "
    "0–5 exploration, 6–9 untouched confirmation.\n"
    "No weights edited. Plan: diagnose losses and behavior, localize a mechanism, "
    "test causal dose-response, and confirm on untouched series.\n"
)
```
