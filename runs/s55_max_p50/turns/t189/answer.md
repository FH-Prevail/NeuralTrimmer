The widening needed is nearly uniform across series (about 1.2 to 1.9 at the far horizons for every grouping). Series-specific calibration adds almost nothing, so this is a global width knob. I'm dropping the fan-width idea for good, since it is not a repair of any specific failure.

A different robustness question comes out of the per-origin table: at origins 8 to 13 the exact v3a-style designed shift (-8 to -10%) beats the realized v3b-1 edit (-4 to -7%), while at origin 6 v3b-1 wins. v3b-1's richer 24-feature target, with large offsetting coefficients such as mnmx -1.57 and s10·mad +2.8, may be partly fitted to the origin 6-9 slices. A safer option is a linear mix of the two decoders (v3a and v3b-1 share the same output path, so averaging their decoders is exact). I'll evaluate that offline now, using the two models' realized forecasts on the same windows (fwd_10 and fwd_11, origins 6 and 7).

```python
qa = D['v3a']['q'].astype(float)   # v3a realized on fwd_10 windows (same windows as fwd_11)
def eval_q(q, m):
    q = np.where(pos[:,None,None], np.maximum(q,0), q)
    ql = ql_win(q, y)
    return ql[m].sum()/D['orig']['abs_y'][m].sum(), (np.abs(y-q[:,:,4]).mean(1)/scl)[m].mean()
m13 = ctx>=13
print('CONF & ctx>=13  (CRPS, MASE) | EXPL & ctx>=13')
for nm_, wgt in [('orig',None),('v3a',0.0),('mix .25 (b)',0.25),('mix .5',0.5),('mix .75 (b)',0.75),('v3b1',1.0)]:
    if wgt is None: q = qo
    else: q = qo + (1-wgt)*(qa-qo) + wgt*(qb-qo)
    cC = eval_q(q, CONF&m13); cE = eval_q(q, (~CONF)&m13)
    print(f'{nm_:12s}: CONF ({cC[0]:.5f}, {cC[1]:.3f}) | EXPL ({cE[0]:.5f}, {cE[1]:.3f})')
for o_ in [6,7]:
    mo = m13&(org==o_)
    print('origin',o_,'CRPS(orig, v3a, mix.5, v3b1):', [round(eval_q(qo + w_*(qb-qo) + (1-w_)*(qa-qo) if w_ is not None else qo, mo)[0],5) for w_ in [None,0.0,0.5,1.0]])
# per-bin gain for mix vs v3b1 at origin 6,7 (CONF)
print('ctx bins (CONF): CRPS rel orig for v3a / mix.5 / v3b1')
for a,b in [(13,20),(21,32),(33,48),(49,999)]:
    mm_ = CONF&(ctx>=a)&(ctx<=b)
    base_ = eval_q(qo, mm_)[0]
    print(f'  {a}-{b}: ', [round(100*(eval_q(qo + w_*(qb-qo) + (1-w_)*(qa-qo), mm_)[0]/base_-1),1) for w_ in [0.0,0.5,1.0]])
```