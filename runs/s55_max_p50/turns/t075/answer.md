Widening the intervals would help only a little (best CRPS 0.1223 → 0.1195, about 2%), and it is the kind of global knob I was told not to rely on. I'll drop it and put the effort into the trend feature. Now I'll check how well the combined slope feature can be read from layer 19's MLP input, since the injection can only be as good as that read-out. I'll test held-out R² for the recent slope d3, the whole-context slope, and the mix osl + 0.6·d3, in σ units, on the fwd_2 EXPL internals (L ≤ 32 and all L).

```python
import numpy as np
sd2 = W.sd.values[i2]
d3_s = np.array([sl(ctx[j],3) for j in i2])/np.where(sd2>0,sd2,np.inf)
d1_s = np.array([sl(ctx[j],1) for j in i2])/np.where(sd2>0,sd2,np.inf)
dall_s = W.dall.values[i2]/np.where(sd2>0,sd2,np.inf)
targets = {'osl':osl2, 'd3':d3_s, 'd1':d1_s, 'dall':dall_s, 'osl+0.6*d3':osl2+0.6*d3_s, 'osl+0.4*d3':osl2+0.4*d3_s}
def heldout_r2(target, lam=1.0, restrict=None):
    idx_tr = tr_i if restrict is None else np.array([i for i in tr_i if restrict[i]])
    idx_va = va_i if restrict is None else np.array([i for i in va_i if restrict[i]])
    Xt,yt = stack_odd(x19, target, idx_tr); Xv,yv = stack_odd(x19, target, idx_va)
    b,xm,ym = ridge_fit(Xt,yt,lam); return round(r2(yt,(Xt-xm)@b+ym),3), round(r2(yv,(Xv-xm)@b+ym),3)
sing = (Lw2<=32); multi = (Lw2>32)
for k,v in targets.items():
    print(f'{k:12s} all-L (train,heldout): {heldout_r2(v)}   L<=32: {heldout_r2(v,restrict=sing)}   L>32: {heldout_r2(v,restrict=multi)}')
print('n EXPL fit/val with L>32:', sum(multi[tr_i]), sum(multi[va_i]))
```