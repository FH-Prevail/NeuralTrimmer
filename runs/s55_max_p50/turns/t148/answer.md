The ridge strengths hardly matter (simulated CRPS varies 0.1115–0.1121 over the whole grid), so I'll use (λx=100, λh=300). Now I'll build v3b-1 from the validated pieces:

- decode `rho_x` (over `x_n`) and `beta` (over `h`) as the level-2 combination of the 24 targets, converted from the realized-shift scale to the designed scale of the existing pattern (×0.88/γ₆);
- rows ±`rho_x` in the 984/316 pair, with `ff1` columns kept at `omega_edit`;
- a rank-1 update `ff1 += omega_edit ⊗ beta` for the readout of the live neurons.

The weights and ingredients are saved, with v3a kept in `best_2`.

```python
# Build v3b-1: H-set level-2 decode over [x_n, h]; pair 984/316 rows, ff1 rank-1 h-readout; same pattern omega as v3a
oofB, cfB, WfB = run_decode(True, 100.0, 300.0)
eB, fB, coefB = level2_eval(oofB, cfB)
print('sim CRPS EXPL oof', round(eB,4), 'CONF', round(fB,4), ' (v3a-style sim .1142/.1139)')
convert = 0.88/gam[-1]
rho_x = convert*(WfB[:1280]@coefB)                    # (1280,)
beta_kept = convert*(WfB[1280:]@coefB)                # (1278,)
beta_full = np.zeros(1280); beta_full[keep]=beta_kept
W0_cur = load('stacked_xf.19.ff0.weight').clone(); W1_cur = load('stacked_xf.19.ff1.weight').clone()
omega_edit = W1_cur[:,984].clone()
W0_new = W0_cur.clone(); W1_new = W1_cur.clone()
W0_new[984] = torch.tensor(rho_x, dtype=torch.float32); W0_new[316] = -torch.tensor(rho_x, dtype=torch.float32)
W1_new = W1_new + omega_edit[:,None]*torch.tensor(beta_full, dtype=torch.float32)[None,:]
# keep the pair columns exactly as before (beta_full is zero at 984/316, so unchanged)
print('pair cols unchanged:', float((W1_new[:,984]-omega_edit).abs().max()), float((W1_new[:,316]+omega_edit).abs().max()))
print('norms: rho_x', float(np.linalg.norm(rho_x)), ' (v3a rho', float(rho_edit.norm()), ')  beta', float(np.linalg.norm(beta_full)), ' ff1 change rel', float((W1_new-W1_cur).norm()/W1_cur.norm()))
np.savez('/work/ingredients_v3b1.npz', rho_x=rho_x, beta_full=beta_full, coef=coefB, tnames=np.array(tnames), convert=convert)
save_edit('stacked_xf.19.ff0.weight', W0_new); save_edit('stacked_xf.19.ff1.weight', W1_new)
print(edited())
with open('/work/notes.md','a') as fh:
    fh.write("- (conv4) v3a convention recovered: rho_edit=.65*(1.8*rho_d-rho_O), omega_edit=(rms_ref/s19)*dnat/(6*.88); pair 984/316 rows +-rho, cols +-omega; z=rho.x_n; x_n=RMSNorm(resid_19+attn_out_19)*pre_ff_ln.scale; target RMS-scaled t=T*rms_o/rms_ref (rms_o = rms of ff1@h).\n- many near-dead L19 neurons (frac_mean ~1e-7..8e-7 vs median 5.7e-4): 316,984,851,15,42,825,81,1059,943,1087,727,377,252,444,605,231,924,752,664,321,523...\n- sim framework (translate original fan; decode on x_n (+h), level-2 Huber on flip-averaged decoded feats; sim reproduces v3a: .1139 vs orig .1332 on CONF L>=13): v3a-style .1142/.1139 (EXPL oof/CONF); +h readout(rank-1 ff1 update) H-set(24 targets incl gated products) .1117/.1116; per-h free rank2 .1101/.1095 (profiles: pi1~[.165,.336,.532,.723,.876,1], pi2=[-.33,-.48,-.49,-.29,.13,.57]).\n- GBM(odd) ceiling with exact feats: -5.5% vs v3a; odd-linear gated -4.5%; decode noise eats most.\n- v3b-1 BUILT (ingredients_v3b1.npz): same dnat pattern, rho_x & beta over [x_n,h] for H-set combo; sim says ~-2% vs v3a. best_2 = v3a (backup).\n")
```