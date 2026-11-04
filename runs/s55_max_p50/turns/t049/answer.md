Let me read the exact forward and decode code: how the quantile "spread" is formed from the heads, how the point head enters, and the order of the standardisation and flip steps. I need this before choosing where an edit can act.

```python
import subprocess
print(subprocess.run("sed -n 79,215p /model/src/timesfm_2p5_torch.py", shell=True, capture_output=True, text=True).stdout)
```