Two clear results:

- **The edit is a pure median shift.** Translating the original fan to v3b-1's median gives CRPS 0.11289, against 0.11282 for v3b-1's own fan, and the widths are unchanged (ratio 0.98 to 1.01).
- **Fan calibration is the one sizeable item left.** The fan is too narrow by about 1.5x at horizons 3 to 6, and per-horizon rescaling would give only -1.8% CRPS with no MASE change. That is a width knob, so it is not what the task asks for.

Before dropping it, I'll check whether the needed widening depends on the series, since a series-specific dependence would make it a real mechanism rather than a global knob. I'll fit the optimal spread scale per context-length bin and per volatility bin on EXPL and evaluate on CONF, compared with the pooled per-horizon scales.

```python
def best_scales(mask_fit, qq, keyfn=None, grid=np.arange(0.8,2.65,0.1)):
    # per-h best spread scale on mask_fit
    out=[]
    for hh in range(6):
        vals=[]
        for s in grid:
            sv=np.ones(6); sv[hh]=s
            q_=scaled(qq,sv)
            ql=(2*np.abs((y[:,hh,None]-q_[:,hh,:])*(((y[:,hh,None]<=q_[:,hh,:]).astype(float))-QS[None,:]))).mean(1)
            vals.append(ql[mask_fit].sum())
        out.append(grid[int(np.argmin(vals))])
    return np.array(out)
volq = np.quantile(vol[ctx>=13],[0.2,0.4,0.6,0.8])
vb = np.digitize(vol, volq)
cbins = [(13,16),(17,20),(21,26),(27,32),(33,48),(49,999)]
print('per-h optimal spread scale (EXPL fit) of v3b1 fan, by context-length bin:')
Sctx = {}
for a,b in cbins:
    mb=(ctx>=a)&(ctx<=b)
    Sctx[(a,b)] = best_scales((~CONF)&mb, qb)
    print(f'  ctx {a}-{b}: ', np.round(Sctx[(a,b)],2))
print('by volatility quintile (std of diff of standardized ctx), bins edges', np.round(volq,3))
Svol = {}
for k in range(5):
    mb=(vb==k)&(ctx>=13)
    Svol[k] = best_scales((~CONF)&mb, qb)
    print(f'  vol bin {k}: ', np.round(Svol[k],2))
def apply_groups(qq, groups):   # groups: list of (mask, scales)
    out = qq.copy()
    for mk, sv in groups:
        out[mk] = scaled(qq[mk], sv)
    return out
m_c = CONF&(ctx>=13)
base_c = crps_q(qb, m_c)
glob = best_scales((~CONF)&(ctx>=13), qb)
q_glob = scaled(qb, glob)
q_ctx = apply_groups(qb, [((ctx>=a)&(ctx<=b), Sctx[(a,b)]) for a,b in cbins])
q_vol = apply_groups(qb, [((vb==k)&(ctx>=13), Svol[k]) for k in range(5)])
print('CONF ctx>=13 CRPS: v3b1 %.5f | per-h global scale %.5f (%.2f%%) | per-ctx-bin %.5f (%.2f%%) | per-vol-bin %.5f (%.2f%%)' % (
    base_c, crps_q(q_glob,m_c), 100*(crps_q(q_glob,m_c)/base_c-1), crps_q(q_ctx,m_c), 100*(crps_q(q_ctx,m_c)/base_c-1), crps_q(q_vol,m_c), 100*(crps_q(q_vol,m_c)/base_c-1)))
# 2-D: ctx bin x vol (3 levels)
vb3 = np.digitize(vol, np.quantile(vol[ctx>=13],[1/3,2/3]))
groups=[]
for a,b in cbins:
    for k in range(3):
        mb=(ctx>=a)&(ctx<=b)&(vb3==k)
        if ((~CONF)&mb).sum()>150:
            groups.append((mb, best_scales((~CONF)&mb, qb)))
q_2d = apply_groups(qb, groups)
print('2-D (ctx bin x vol tercile) per-h scales: CONF CRPS %.5f (%.2f%%)'%(crps_q(q_2d,m_c), 100*(crps_q(q_2d,m_c)/base_c-1)))
# same check for the optimum applied to MASE-neutral? (median untouched) -> mase unchanged by construction
```