There is a zero-scale (constant-context) window in the explore set, so the MASE came out as infinity. I'll mask those out. The gated design gives CRPS 0.1097 (−15.5%) and MASE 3.313 (−16.8%) on the natural-mix confirm windows, but I need the baselines on exactly the same windows and weights. I'll evaluate v3a and v3b-1 under the same simulation and break everything down by length bin, which will show whether the long-context failure is fixed and whether the gated design costs anything on short contexts.

```python
# Mask zero-scale windows; compare v3a / v3b-1 / gated50 on the same windows (natural-mix weights), per length bin
good = scaleL>0
ex2 = ex2[good[ex2]]; cf2 = cf2[good[cf2]]
# recompute everything depending on ex2/cf2
grp2 = pd.factorize(D_L.item.values)[0]
oof2, cf2p, Wf2 = decode_general(Tm2)
w_ex = win_weights(ex2); w_cf = win_weights(cf2); yex2 = tgt6_L[ex2]
def S_v3a_dec(idx):   # v3a realized S6: (gam6/.88) * z/(rms_o/rms_ref) with z = rho_edit.x_n (flip-avg)
    out=np.zeros(len(idx))
    for f,sgn in [(0,1),(1,-1)]:
        z_ = XN_all[idx,f,:].astype(np.float64)@rho_edit.numpy().astype(np.float64)
        out += 0.5*sgn*z_/(RMS_all[idx,f]/rms_ref)
    return out*(gam[-1]/0.88)
S_oof2, S_cf2, c2 = l2_eval(oof2, cf2p, 0.1)
designs = {'original':(np.zeros(len(cf2)),np.zeros(len(ex2))),
           'v3a':(S_v3a_dec(cf2), S_v3a_dec(ex2)),
           'v3b-1':(decode_S(cf2,rho_cur,beta_cur), decode_S(ex2,rho_cur,beta_cur)),
           'gated50':(S_cf2, S_oof2)}
rows=[]
for nm,(Sc,Se) in designs.items():
    cc,mc = sim_w(cf2,Sc,w_cf); ce,me = sim_w(ex2,Se,w_ex)
    rows.append((nm, ce, me, cc, mc))
print(pd.DataFrame(rows, columns=['design','EXPL_CRPS','EXPL_MASE','CONF_CRPS','CONF_MASE']).round(4).to_string())
# per length bin on CONF (unweighted within bin)
Lc = Lv[cf2]
rows=[]
for lo,hi in [(13,20),(21,32),(33,40),(41,60),(61,100),(101,300)]:
    m=(Lc>=lo)&(Lc<=hi); idm=cf2[m]
    r=[f'{lo}-{hi}', int(m.sum())]
    for nm,(Sc,Se) in designs.items():
        r+= [sim_eval(idm, Sc[m])[0]]
    for nm,(Sc,Se) in designs.items():
        r+= [sim_eval(idm, Sc[m])[1]]
    rows.append(r)
print(pd.DataFrame(rows, columns=['L','n']+[f'crps_{n}' for n in designs]+[f'mase_{n}' for n in designs]).round(4).to_string())
```