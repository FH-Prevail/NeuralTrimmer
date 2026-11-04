Pooled over horizons, the original model carries only 1–74% of the whole-context drift, v3a carries about 1.0–1.4 times it, and the actual 6-step moves carry about 1.3–2.0 times it. The 41–60 bin stands out: the original fraction is only 0.10, yet v3a gains just 2.7% in CRPS there. I'll test it offline: translate the original quantile fan so its median follows `last + c·h·dall` and find the CRPS-best `c` per length bin (and with an added blend of the model's own median).

```python
# Offline: CRPS-optimal drift factor c by length bin, fan translated; also blend with own median
def crps_fan(qbase, med_new, med_base, y):
    q = qbase + (med_new - med_base)[:,:,None]
    return crps_w(q, y)
med_o = qo[:,:,4]; med_e = qe[:,:,4]
H = np.arange(1,7)[None,:]
dall_raw = (Fd.dall.values*sd)           # drift per step in raw units
cs = [0,0.5,1.0,1.5,2.0,2.5,3.0]
res=[]
for lo,hi in bins:
    m=((Fd.L>=lo)&(Fd.L<=hi)).values
    den=np.abs(Y[m]).sum()
    row=[f'{lo}-{hi}', int(m.sum())]
    for c in cs:
        med_new = last[m][:,None] + c*H*dall_raw[m][:,None]
        row.append(crps_fan(qo[m], med_new, med_o[m], Y[m]).sum()/den)
    # blends: a*(c*drift)+(1-a)*own_orig  with c=1.8
    for a in [0.5,0.65,0.8]:
        med_new = (1-a)*med_o[m] + a*(last[m][:,None] + 1.8*H*dall_raw[m][:,None])
        row.append(crps_fan(qo[m], med_new, med_o[m], Y[m]).sum()/den)
    row.append(crps_w(qe[m],Y[m]).sum()/den)
    res.append(row)
print(pd.DataFrame(res, columns=['L','n']+[f'c={c}' for c in cs]+['a.5','a.65','a.8','v3a_real']).round(4).to_string())
```