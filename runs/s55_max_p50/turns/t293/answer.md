The per-quantile result shows a clear asymmetry: the best strength is 0.4–0.6 for the 10–20% quantiles and 1.3–1.5 for the 80–90% quantiles. That is the up-drift asymmetry of M4. Since it is odd in the shift, flip-averaging cannot represent it. The even part (width growing with |shift|) is worth only about −2% CRPS and none of MASE, which is the same size as a global width knob, so I keep my earlier decision not to build a widening edit. 

Before deciding how to use the remaining passes, I'm re-reading the forecast procedure in ARCHITECTURE.md to make sure no asymmetry-capable path (such as the non-negativity step) is being missed.

```python
doc = open('/model/ARCHITECTURE.md').read()
print(len(doc))
import re
i = doc.lower().find('flip')
print(doc[max(0,i-1500):i+3500])
```