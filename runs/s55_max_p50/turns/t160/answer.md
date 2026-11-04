With H + g4 features and natural weights, the simulated headroom is real: the free per-horizon fit gives confirm CRPS 0.1068 and MASE 3.223 against 0.1091 and 3.300 for the fixed profile. A rank-2 profile captures almost all of it (0.1069 / 3.229), and the best rank-1 profile only about 40% of it. A rank-2 design needs reliable output patterns for arbitrary horizon profiles, and my regression-based pattern builder was not reproducing the old `dnat` (cos 0.69). So I'll measure the patterns' effect directly with the forward tool, as a causal identification experiment:

- Build six basis patterns e_h, each meant to shift only horizon h by one sigma unit (natural-variation regression, last value fixed).
- Drive each through its own near-dead neuron pair with an independent, decorrelated random scalar whose values I can compute offline for every window.
- One forecast pass on windows I already have activations for, then regress the realized forecast changes on those scalars to get the full 6×6 realized response matrix.

Inverting that matrix later gives patterns with exactly the profiles the level-2 fit wants, with dilution and head nonlinearity included. Here I build the probe edit, starting from the original weights.

```python
# Build the 6-basis response probe: pairs (984,316),(851,15),(42,825),(81,1059),(943,1087),(727,377); drivers decorrelated random projections of x_n
rng6 = np.random.default_rng(123)
K=60; Vk = Vt_[:K]; scK = Xc@Vk.T
lam_=1e-3
Bm_ = np.linalg.solve(scK.T@scK+lam_*len(scK)*np.eye(K), scK.T@(Tz-Tz.mean(0)))     # (K,7) regression of [Z1..Z6,last] on PC scores
E_basis = []                                                          # e_h in resid_20 units per unit shift at horizon h
for hh in range(6):
    dlt = np.zeros(7); dlt[hh]=1.0
    c_ = Bm_@np.linalg.solve(Bm_.T@Bm_, dlt); E_basis.append(Vk.T@c_)
E_basis=np.array(E_basis)                                              # (6,1280)
print('||e_h||', np.linalg.norm(E_basis,axis=1).round(1), ' ||dnat||', float(np.linalg.norm(ing['dnat'])))
pairs6 = [(int(order[2*i+1]), int(order[2*i])) for i in range(1)] + [(851,15),(42,825),(81,1059),(943,1087),(727,377)]
print('pairs', pairs6)
# drivers: random directions -> z_bar on calibration windows (passes 8,9), then whiten
cal = np.where(np.isin(D_L['pass'].values,[8,9]) & (D_L.L.values>=6))[0]
R0 = rng6.standard_normal((6,1280))
def zbar(idx, Rm):                                                      # Rm (m,1280) -> (n,m) flip-averaged RMS-scaled scalars
    out=np.zeros((len(idx),Rm.shape[0]))
    for f,sgn in [(0,1),(1,-1)]:
        out += 0.5*sgn*(XN_all[idx,f,:].astype(np.float64)@Rm.T)/(RMS_all[idx,f]/rms_ref)[:,None]
    return out
Zb = zbar(cal, R0); C_ = np.cov(Zb.T); print('corr of raw drivers:\n', np.corrcoef(Zb.T).round(2))
evl,evc = np.linalg.eigh(C_); Wh = evc@np.diag(evl**-0.5)@evc.T
R1 = Wh@R0                                                              # whitened drivers: cov of z_bar = I
A_amp = 0.6
R1 = R1*A_amp
Zb1 = zbar(cal, R1); print('std of z_bar per driver', Zb1.std(0).round(3), ' max |corr|', np.abs(np.corrcoef(Zb1.T)-np.eye(6)).max().round(3))
W0o_t = load_original('stacked_xf.19.ff0.weight').clone(); W1o_t = load_original('stacked_xf.19.ff1.weight').clone()
W0_pr = W0o_t.clone(); W1_pr = W1o_t.clone()
for hh,(na,nb) in enumerate(pairs6):
    W0_pr[na] = torch.tensor(R1[hh],dtype=torch.float32); W0_pr[nb] = -torch.tensor(R1[hh],dtype=torch.float32)
    om = torch.tensor((rms_ref/s19_o.numpy())*E_basis[hh], dtype=torch.float32)
    W1_pr[:,na] = om; W1_pr[:,nb] = -om
save_edit('stacked_xf.19.ff0.weight', W0_pr); save_edit('stacked_xf.19.ff1.weight', W1_pr)
np.savez('/work/probe6.npz', E_basis=E_basis, R1=R1, pairs=np.array(pairs6), A_amp=A_amp, cal=cal, Zb1=Zb1)
# rms of added pre-norm vector relative to rms_o (dilution scale) for typical window
om_all = np.array([ (rms_ref/s19_o.numpy())*E_basis[h] for h in range(6)])
rel = np.sqrt(((Zb1@om_all)**2).mean(1))/ (rms_ref)   # rms(Delta_pre)/rms_ref (z-bar based, rough)
print('rms(Delta)/rms_ref: median', np.median(rel).round(3), ' 90%', np.quantile(rel,.9).round(3))
# forecast request: items of passes 8,9, origins 6..9
items_cal = sorted(set(D_L.item.values[cal])); print(len(items_cal), 'items; windows', len(cal))
req2 = {"type":"forecast","model":"edited","items":[str(i) for i in items_cal],"origins":[6,7,8,9]}
json.dump(req2, open('/work/cal_req.json','w')); print(json.dumps(req2)[:200])
print(json.dumps(req2))
```