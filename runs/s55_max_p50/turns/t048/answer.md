The damping depends strongly on context length. For the shortest contexts (≤13 values) the model passes on only 4% of the whole-context slope, and that rises through 32%, 57%, 70% and 97% as the context grows. Meanwhile the actual series continue at 1.3–2× the slope in every bucket. Monotone up-trends are damped hardest, and these windows carry a large share of the loss. This looks like a specific failure: the network barely extrapolates trends when most of the single real patch is padding. Before testing mechanisms with the forward tool, I'll read the exact RevIN and normalization code to know what the network actually sees (statistics, padding, mask bits).

```python
import subprocess
print(open('/model/src/normalization.py').read())
print('=======util')
print(open('/model/src/util.py').read())
print('=======grep torch')
print(subprocess.run("grep -n 'def \\|revin\\|running\\|mask\\|stats\\|flip\\|infer_is_positive' /model/src/timesfm_2p5_torch.py | head -120", shell=True, capture_output=True, text=True).stdout)
```