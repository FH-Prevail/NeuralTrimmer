Findings from the weighted fits (validation items, simulator):
- **Length reweighting:** weighting the fit to the evaluation's context-length mix hurts, because it leans on the scarce long windows.
- **Origin restriction:** using only origins 6-7 is slightly worse than using all origins.
- **Origin weights:** weights of 1 / 0.5 / 0.25 for origins 6-7 / 8-9 / 10+ are marginally best, at -18.27%/-20.36%, with the optimal strength still about 0.8-0.85. This tilt is reasonable for the real windows at origin 0.

Now I'll build the final candidate v5:
1. **Training data.** The label-clipped target, ν = 0.03 and the origin weights, fit on all windows from items with md5 < 750. That is the exploration items plus the lower half of the confirmation items.
2. **Honest check.** Evaluate on the untouched hold-out items (md5 ≥ 750) in the simulator, against v4b with the same windows and the same strength sweep.
3. **Edit builder.** Re-implement the edit construction, since the builder was lost with the kernel, and verify it by rebuilding v4b exactly from its stored ingredients before using it for v5.

```python
# Fit v5 decoder (md5<750, origin weights), sim on HOLD vs v4b, rebuild edit builder and verify on v4b.
trn2 = np.where(valid & (m6<750))[0]; org2 = W6.origin.values[trn2]
w2 = np.where(org2<=7,1.0,np.where(org2<=9,0.5,0.25))
Xt2 = torch.from_numpy(X6[trn2].reshape(-1,2560)); ro2 = ro[trn2].reshape(-1); sg2 = np.tile([1.0,-1.0], len(trn2))
t2 = torch.from_numpy((np.repeat(sstar_c[trn2],2)*sg2*ro2/(K*rms_ref)).astype(np.float32))
wr2 = torch.from_numpy(np.repeat(w2,2).astype(np.float32)).sqrt()
Xw = Xt2*wr2[:,None]; tw = t2*wr2; sw = float((wr2**2).sum())
G2 = (Xw.T@Xw).double()/sw; b2 = (Xw.T@tw).double()/sw
beta_v5 = torch.linalg.solve(G2+0.03*torch.diag(G2).mean()*torch.eye(2560,dtype=torch.double), b2).float().numpy()
del Xw, Xt2
np.save('/work/beta_v5_unscaled.npy', beta_v5)
print('n train windows', len(trn2), ' beta norm', np.linalg.norm(beta_v5), ' pair neuron coefs h984,h316:', beta_v5[1280+984], beta_v5[1280+316])
# --- honest sim on HOLD
hold_idx = np.where(valid & (m6>=750) & W6.origin.isin([6,7]).values)[0]; wh = len_weights(hold_idx)
def decode_idx(idx, beta):
    return K*rms_ref*0.5*((X6[idx,0,:]@beta)/ro[idx,0]-(X6[idx,1,:]@beta)/ro[idx,1])
Sh5 = np.zeros(n6); Sh5[hold_idx] = decode_idx(hold_idx, beta_v5)
Sv4 = np.zeros(n6); Sv4[hold_idx] = 0.83*T_old[hold_idx]
print('HOLD n=',len(hold_idx),' orig crps', eval_sim(hold_idx, Q6[hold_idx])[2])
print(' v4b decode sim: plain', eval_sim(hold_idx, sim_eval(hold_idx,Sv4,1.0))[:2], ' mix', eval_sim_w(hold_idx, sim_eval(hold_idx,Sv4,1.0), wh), ' | lam .9:', eval_sim(hold_idx, sim_eval(hold_idx,Sv4,0.9))[:2])
for lam in (0.7,0.8,0.85,0.9,1.0):
    qq = sim_eval(hold_idx, Sh5, lam); print(f' v5 lam {lam}: plain', eval_sim(hold_idx,qq)[:2], ' mix', eval_sim_w(hold_idx,qq,wh))
# --- edit builder, verify on v4b
om = np.load('/work/ingredients_v3.npz', allow_pickle=True)['omega_unit'].astype(np.float64); fcoef = 0.18939
W0o = load_original('stacked_xf.19.ff0.weight').numpy().astype(np.float64); W1o = load_original('stacked_xf.19.ff1.weight').numpy().astype(np.float64)
def build_edit(rho_x, beta_full, a=984, b=316, f=fcoef):
    W0 = W0o.copy(); W1 = W1o.copy()
    bf = beta_full.copy(); bf[[a,b]] = 0.0
    W1 = W1 + f*np.outer(om, bf)                      # rank-1 on non-pair columns
    W0[a,:] = rho_x; W0[b,:] = -rho_x
    W1[:,a] = f*om; W1[:,b] = -f*om
    return W0.astype(np.float32), W1.astype(np.float32)
e0, e1 = build_edit(I4['rho_x'], I4['beta_full'])
r0 = np.load('/work/best_4/stacked_xf.19.ff0.weight.npy'); r1 = np.load('/work/best_4/stacked_xf.19.ff1.weight.npy')
print('builder vs v4b: ff0 max diff', np.abs(e0-r0).max(), ' ff1 max diff', np.abs(e1-r1).max(), ' |omega|', np.linalg.norm(om))
```