The long-context pass is saved (3,585 windows from 239 items; the confirm items among them are held out). I'll append these windows to the decode dataset (`x_n`, `h`, `rms_o`, features, original forecasts, targets) and first measure how the current v3b-1 decode would behave on them in the simulation. I'll also add a MASE computation to the simulation, since the long-context harm shows up mostly in MASE.

```python
# Append long-context pass (fwd_12) to the decode dataset; recompute features; sim of current v3b-1 decode on long CONF windows
d12 = load_pass(12); n12 = len(d12['meta']['item_id'])
a12 = torch.tensor(np.asarray(d12['resid_19'])+np.asarray(d12['attn_out_19']))
XN12 = (rmsn(a12)*pre_o).numpy(); h12 = torch.tensor(np.asarray(d12['mlp_19']))
m12 = h12@W1o_.T; RMS12 = torch.sqrt((m12*m12).mean(-1)+1e-6).numpy()
err12 = float((a12+s19_o*m12/torch.sqrt((m12*m12).mean(-1)+1e-6)[...,None]-torch.tensor(np.asarray(d12['resid_20']))).abs().max()); print('identity err', err12)
XN_all = np.concatenate([XN, XN12]); HN_all = np.concatenate([HN, h12.numpy()]); RMS_all = np.concatenate([RMS, RMS12])
fq_L = np.concatenate([fq, np.asarray(d12['forecast_q']).astype(np.float64)]); Y_L = np.concatenate([Yd, np.asarray(d12['y'])])
rec12 = [(12, i, int(o), int(L)) for i,o,L in zip(d12['meta']['item_id'], d12['meta']['origin'], d12['meta']['context_length'])]
D_L = pd.concat([D, pd.DataFrame(rec12, columns=['pass','item','origin','L'])], ignore_index=True); D_L['split']=D_L.item.map(split_of)
ctx_L = [hist[i][:len(hist[i])-o] for i,o in zip(D_L.item, D_L.origin)]
sdL = np.array([c.std() for c in ctx_L]); lastL = np.array([c[-1] for c in ctx_L]); sdL1=np.where(sdL>0,sdL,1.0)
scaleL = np.array([np.abs(np.diff(c)).mean() for c in ctx_L])           # MASE scale (history mean abs y-o-y change)
FD_L = pd.DataFrame([feat2(c) for c in ctx_L]).fillna(0.0)
for j in range(6): FD_L[f'O{j+1}'] = (fq_L[:,j,4]-lastL)/sdL1
FD_L['dall6']=6*FD_L['dall']; FD_L['mnmx']=FD_L['mn']-FD_L['mx']; FD_L['fu']=FD_L['fracup']-0.5
FD_L['s5']=6*FD_L['o5']; FD_L['s10']=6*FD_L['o10']; FD_L['s32']=6*FD_L['o32']; FD_L['curv6']=6*FD_L['curv']
FD_L['lnLc']=np.log(D_L.L.values)-3.4
for g in ['vol','lnLc','mad']:
    for b in base_t: FD_L[f'{b}*{g}']=FD_L[b]*FD_L[g]
Tm_L = FD_L[tnames].values
print(XN_all.shape, D_L.groupby(['pass','split']).size().to_dict())
Lv = D_L.L.values
print('L>60 windows:', int((Lv>60).sum()), ' by split', D_L[Lv>60].split.value_counts().to_dict(), ' L>80:', int((Lv>80).sum()))
def mase_w(q, idx):   # per-window MASE given quantile arrays q (len(idx),6,9)
    return (np.abs(Y_L[idx]-q[:,:,4]).mean(axis=1))/scaleL[idx]
def sim_eval(idx, S6, prof_=prof):
    shift = S6[:,None]*prof_[None,:]*sdL1[idx][:,None]
    q = fq_L[idx]+shift[:,:,None]
    return crps_w(q, Y_L[idx]).sum()/np.abs(Y_L[idx]).sum(), mase_w(q, idx).mean()
# current v3b-1 decode applied to every window (x_n, h from original passes): S6_hat = z*rms_ref/rms_o averaged over flips
rho_cur = rho_x/convert; beta_cur = beta_full/convert           # S6-scale decode vectors
def decode_S(idx, rho_, beta_):
    out=np.zeros(len(idx))
    for f,sgn in [(0,1),(1,-1)]:
        z_ = XN_all[idx,f,:].astype(np.float64)@rho_ + HN_all[idx,f,:].astype(np.float64)@beta_
        out += 0.5*sgn*z_/(RMS_all[idx,f]/rms_ref)
    return out
long_cf = np.where((D_L.split=='CONF').values & (Lv>60))[0]; long_ex = np.where((D_L.split=='EXPL').values & (Lv>60))[0]
for nm, idx in [('long CONF',long_cf),('long EXPL',long_ex),('short CONF L13-60',np.where((D_L.split=='CONF').values&(Lv>=13)&(Lv<=60)&(D_L['pass'].values!=12))[0])]:
    S6h = decode_S(idx, rho_cur, beta_cur)
    c0,m0 = sim_eval(idx, np.zeros(len(idx))); c1,m1 = sim_eval(idx, S6h)
    print(f'{nm:20s} n={len(idx):5d}  orig CRPS {c0:.4f} MASE {m0:.3f} | v3b-1 decode sim CRPS {c1:.4f} MASE {m1:.3f}')
```