v2 generalises, so the next question is how much headroom is left and where. This offline step uses only the fwd_6 forecasts. First I'll check that I can reproduce the window-level CRPS exactly. Then I'll fit a richer linear post-hoc correction on EXPL and score it on CONF to see which features (slope, last diff, level deviation, context length) still carry signal after v2.

```python
import numpy as np, pandas as pd
hist={str(r.item_id):np.asarray(r.history,dtype=np.float64) for r in PRACTICE.itertuples()}
qs=np.arange(1,10)/10
def crps_win(q,y):  # q (n,6,9), y (n,6) -> per-window sum over h of mean over q of pinball*2
    e=y[:,:,None]-q
    ind=(y[:,:,None]<=q).astype(float)
    return (2*np.abs(e*(ind-qs[None,None,:]))).mean(axis=2).sum(axis=1)
ye=fe['y']; qe=fe['q']; qo=fo['q']
c_e=crps_win(qe,ye); print('check ql_sum', np.abs(c_e-fe['ql_sum']).max(), c_e[:3], fe['ql_sum'][:3], 'sum|y| per window?', fe['abs_y'][:3], np.abs(ye[:3]).sum(1))
# contexts
org=fo['origin'].astype(int)
ctxs=[hist[i][:len(hist[i])-k] for i,k in zip(ids,org)]
tg=np.array([hist[i][len(hist[i])-k:len(hist[i])-k+6] for i,k in zip(ids,org)])
print('target match', np.abs(tg-ye).max())
```