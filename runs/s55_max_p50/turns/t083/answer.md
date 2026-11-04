fwd_6 sampled items from both halves of the split, so I'll recompute its gain separately for EXPL and CONF offline from the per-window outputs, which costs no forward pass. I'll also break the remaining loss down by context length and trend regularity to see what v2 still gets wrong.

```python
import numpy as np, pandas as pd
fo=np.load('/work/fwd_6/forecast_original.npz', allow_pickle=True); fe=np.load('/work/fwd_6/forecast_edited.npz', allow_pickle=True)
ids=fo['item_id'].astype(str); assert (ids==fe['item_id'].astype(str)).all()
split_map=dict(zip(PRACTICE.item_id.astype(str), PRACTICE.split))
sp=np.array([split_map[i] for i in ids])
W=pd.DataFrame({'id':ids,'origin':fo['origin'],'cat':fo['category'],'L':fo['context_length'],'split':sp,
                'qlo':fo['ql_sum'],'qle':fe['ql_sum'],'ay':fo['abs_y'],'mo':fo['mase'],'me':fe['mase']})
def agg(d):
    return pd.Series({'n':len(d),'crps_o':d.qlo.sum()/d.ay.sum(),'crps_e':d.qle.sum()/d.ay.sum(),
                      'dCRPS%':100*(d.qle.sum()/d.qlo.sum()-1),'mase_o':d.mo.mean(),'mase_e':d.me.mean(),'dMASE%':100*(d.me.mean()/d.mo.mean()-1)})
print(W.groupby('split').apply(agg).round(4))
W['Lbin']=pd.cut(W.L,[0,13,17,20,24,32,48,64,100,300])
print(W.groupby('Lbin').apply(agg).round(3))
print(W.groupby('origin').apply(agg).round(3))
print(W.groupby('cat').apply(agg).round(3))
print('ql shape', fo['q'].shape, 'coverage etc in summary above')
```