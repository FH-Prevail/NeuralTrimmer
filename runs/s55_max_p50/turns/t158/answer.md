Under natural-mix weights with the same windows, the simulated numbers on confirm windows are:

| design | CRPS | MASE |
|---|---|---|
| original | 0.1299 | 3.983 |
| v3a | 0.1112 | 3.396 |
| v3b-1 | 0.1089 | 3.313 |
| fully gated (50 targets) | 0.1098 | 3.314 |

The fully gated design fixes long contexts (61–100: CRPS 0.0681 → 0.0639 and MASE 3.59 → 3.36, against 3.53 for the original), but it loses on short contexts (13–20: 0.1147 → 0.1163) because 50 separately decoded targets add decode noise. So the targeted fix is to keep the proven 24-target set and add length-gated copies only for the long regime, g4 (L > 60), and perhaps g3 (41–60).

```python
# Targeted gating: H-set (24 targets, retrained on D_L) + g4-gated (and g3-gated) copies of base features
Tm_H = FD_L[tnames].values
ext_base = ['O6','O3','dall6','s5','s10','s32','curv6','lev','mnmx','last5','d1','fu']
def gated_cols(gname):
    lo,hi=gates[gname]; ind=((Lv>=lo)&(Lv<=hi)).astype(float)
    return np.stack([FD_L[b].values*ind for b in ext_base],axis=1)
sets_g = {'H-new (24)':Tm_H,
          'H + g4 (36)':np.concatenate([Tm_H, gated_cols('g4')],axis=1),
          'H + g4 + g3 (48)':np.concatenate([Tm_H, gated_cols('g4'), gated_cols('g3')],axis=1)}
res_g={}
rows=[]
for nm,Tmat in sets_g.items():
    o_, c_, Wf_ = decode_general(Tmat)
    S_o, S_c, cf_ = l2_eval(o_, c_, 0.1)
    ce,me = sim_w(ex2,S_o,w_ex); cc,mc = sim_w(cf2,S_c,w_cf)
    res_g[nm]=(S_o,S_c,cf_,Wf_)
    rows.append((nm, ce, me, cc, mc))
    # per-bin CONF
    Lc=Lv[cf2]; pb=[]
    for lo,hi in [(13,20),(21,32),(33,40),(41,60),(61,100),(101,300)]:
        m=(Lc>=lo)&(Lc<=hi); pb.append(round(sim_eval(cf2[m], S_c[m])[0],4))
    print(nm, 'CONF crps per bin', pb, flush=True)
print(pd.DataFrame(rows, columns=['design','EXPL_CRPS','EXPL_MASE','CONF_CRPS','CONF_MASE']).round(4).to_string())
print('reference v3b-1 decode: CONF .1089/3.3125 ; orig per-bin crps [.1438,.1703,.0796,.0975,.0620,.0657]; v3b-1 [.1147,.1418,.0714,.0843,.0681,.0746]')
```