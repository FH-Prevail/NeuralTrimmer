The rebuilt features match F_v4 exactly, except `fu`, which differs on a few windows. On the validation items (md5 500-749, origins 6 and 7, n = 6,117) the v4b decoder gives -17.51% CRPS and -19.79% MASE in the simulator. The pure exact-feature oracle reaches -17.2% at 0.8 strength and is over-scaled at 1.0, so its optimum is below 0.8. The label-optimal shift is very noisy: the oracle's R² on it is 0.26. Now the main experiment is the stacked ridge decoder from the layer-19 MLP activations. The target mixes the oracle and the label shift, (1−a)·T_oracle + a·clip(s*), expressed in realized-shift units. The decode is scaled by the validated conversion (K = 0.83/(mult/conv) = 0.746 and rms_ref) and corrected for the post-FF RMSNorm dilution with the per-window MLP output scale. I'll sweep the mix a and the ridge strength ν, calibrate a scalar strength on the validation items, and compare with v4b's -17.51/-19.79.

```python
# Stacked ridge decode of target T_mix=(1-a)*T_or+a*clip(s*) fit on trn (md5<500), evaluated in sim on VAL; sweep a, nu, lam.
K = 0.83/(mult/conv); print('K', round(K,4))
tr_idx = np.where(trn)[0]
Xt = torch.from_numpy(X6[tr_idx].reshape(-1,2560))
G = (Xt.T@Xt).double()/len(Xt); cG = torch.diag(G).mean(); print('Gram done, mean diag', float(cG))
roi = ro[tr_idx].reshape(-1); sgn = np.tile([1.0,-1.0], len(tr_idx))
def targ_rows(S): return torch.from_numpy((np.repeat(S[tr_idx],2)*sgn*roi/(K*rms_ref)).astype(np.float32))
def solve_decode(S, nu):
    b = (Xt.T@targ_rows(S)).double()/len(Xt)
    return torch.linalg.solve(G+nu*cG*torch.eye(2560,dtype=torch.double), b).float().numpy()
Xv0 = X6[vi,0,:]; Xv1 = X6[vi,1,:]
def decode_val(beta): 
    return K*rms_ref*0.5*((Xv0@beta)/ro[vi,0]-(Xv1@beta)/ro[vi,1])
lams = (0.8,1.0,1.2,1.4,1.6,1.8)
res = {}
print('a   nu    | best lam | crps% mase% (VAL) | corr(Shat,s*) | std Shat')
for a_mix in (0.0,0.5,1.0):
    Smix = (1-a_mix)*T_or + a_mix*sstar_c
    for nu in (0.003,0.01,0.03,0.1,0.3):
        beta = solve_decode(Smix, nu); Sh = decode_val(beta)
        best=None
        for lam in lams:
            r = eval_sim(vi, sim_eval(vi, np.pad(Sh,(0,0)) if False else np.where(np.isin(np.arange(n6),vi), 0, 0)+0 if False else None) if False else None) if False else None
        # direct computation on vi
        full = np.zeros(n6); full[vi] = Sh
        outs = [(lam,)+eval_sim(vi, sim_eval(vi, full, lam)) for lam in lams]
        bst = min(outs, key=lambda r: r[1])
        res[(a_mix,nu)] = (beta, bst)
        print(f'{a_mix:.1f} {nu:5.3f} | lam {bst[0]:.1f} | {bst[1]:6.2f} {bst[2]:6.2f} | {np.corrcoef(Sh, sstar_c[vi])[0,1]:.3f} | {Sh.std():.2f}')
```