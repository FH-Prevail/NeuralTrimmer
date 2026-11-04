The probe shows something decisive: the network extrapolates clean trends almost perfectly. A ramp of 8–96 values, including down-ramps, zigzag noise and 7% exponential growth, is continued at 0.9–1.06 of the true slope. So the damping on real data is not a built-in refusal to extrapolate. It is selective. Looking back at the earlier slope table by trend consistency (dn = mean change over mean absolute change, equal to 1 for a monotone series):

| dn bucket (up-trends) | Model's slope ratio | Actual slope ratio |
|---|---|---|
| ≥ 0.98 (monotone) | 0.96 | 1.8 |
| 0.73–0.98 | 0.48 | 1.7 |
| 0.35–0.73 | −0.21 | 1.7 |
| < 0.35 | −0.83 | 2.5 |

The network treats random-walk-like contexts as mean-reverting noise, while real yearly series keep drifting. Before choosing a mechanism, I'll check what my earlier layer-19 edit actually changed (rank and norm of the difference).

```python
import torch, numpy as np
Wo = load_original('stacked_xf.19.ff1.weight'); We = load('stacked_xf.19.ff1.weight')
D = (We-Wo)
print('norm orig', Wo.norm().item(), ' norm delta', D.norm().item(), ' rel', (D.norm()/Wo.norm()).item())
U,Sv,Vh = torch.linalg.svd(D)
print('top singular values of delta:', Sv[:6].numpy().round(4), ' rank@1e-3 rel:', int((Sv>1e-3*Sv[0]).sum()))
# which rows/cols are touched
rn = D.norm(dim=1); cn = D.norm(dim=0)
print('rows touched (out dims) top:', torch.topk(rn,5).indices.tolist(), rn.topk(5).values.numpy().round(4))
print('cols touched (neurons) top:', torch.topk(cn,5).indices.tolist(), cn.topk(5).values.numpy().round(4), ' n cols nonzero:', int((cn>1e-8).sum()))
```