The post-norm arithmetic holds exactly (max error 1.2e-4), so for any captured window I can compute precisely how an added MLP-19 output would change resid_20. Decode R² with a single pass is the same as before (about 0.83), so more windows are needed. I'll print block 2 for the next pass.

```python
import json
blocks=json.load(open('/work/expl_blocks.json'))
print(json.dumps(blocks[1],separators=(',',':')))
```