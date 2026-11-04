The scan shows many near-dead neurons in layer 19: besides 316 and 984, there are 851, 15, 42, 825, 81, 1059, 943, 1087 and more. Each contributes about 1e-7 of the MLP output energy on average (the median neuron is about 6e-4), and at most about 4e-4 in any window. Overwriting them leaves the original function on this data essentially untouched, so I have enough free pairs for a two- or three-pattern edit.

The two-pattern edit needs new output patterns (the effect of adding a vector to the final residual stream on the horizon-wise point forecasts), built like `dnat`. The construction code is lost, so I'll rebuild it and validate it against the saved `dnat`: regress the horizon-wise standardized forecast levels Z_h and the last-value feature on the top-K principal components of resid_20 (natural variation), then solve for the minimum-norm change in that subspace that moves Z_h by h while keeping the last-value feature fixed. If the cosine with the saved `dnat` is high, the machinery is right and I can build any horizon profile.

```python
# Rebuild natural-variation pattern machinery on resid_20; validate against saved dnat (dZ_h = h, last fixed)
R20=[]; recs2=[]
fq_all=[]; meta_all=[]
for k in [2,7,8,9]:
    d=P[k]; R20.append(np.asarray(d['resid_20']).astype(np.float32)); fq_all.append(np.asarray(d['forecast_q']).astype(np.float64))
    for i in range(len(d['meta']['item_id'])): meta_all.append((k, d['meta']['item_id'][i], int(d['meta']['origin'][i]), int(d['meta']['context_length'][i])))
R20=np.concatenate(R20); fq_all=np.concatenate(fq_all)
M2=pd.DataFrame(meta_all, columns=['pass','item','origin','L'])
ctx_all=[hist[i][:len(hist[i])-o] for i,o in zip(M2.item,M2.origin)]
mu_all=np.array([c.mean() for c in ctx_all]); sg_all=np.array([c.std() for c in ctx_all]); last_all=np.array([c[-1] for c in ctx_all])
okk = (M2.L.values>=13)&(sg_all>0)
Zt = (fq_all[:,:,4]-mu_all[:,None])/np.where(sg_all>0,sg_all,1)[:,None]      # (n,6) standardized forecast levels
ul = (last_all-mu_all)/np.where(sg_all>0,sg_all,1)
print(R20.shape, okk.sum(), 'Z std by h', Zt[okk].std(0).round(2), 'last-feature corr with Z1', np.corrcoef(ul[okk],Zt[okk,0])[0,1].round(3))
# stack flips: flip1 targets negated
Xr = np.concatenate([R20[okk,0,:], R20[okk,1,:]]).astype(np.float64)
Tz = np.concatenate([np.c_[Zt[okk], ul[okk]], -np.c_[Zt[okk], ul[okk]]])          # (2n,7)
mu_r = Xr.mean(0); Xc = Xr-mu_r
U_,S_,Vt_ = np.linalg.svd(Xc, full_matrices=False)
print('top singular values', S_[:8].round(1), ' var explained by K=60:', round(float((S_[:60]**2).sum()/(S_**2).sum()),4))
def nat_pattern(delta, K=60, lam=1e-3, whiten=False):
    Vk=Vt_[:K]                          # (K,1280) PC directions
    sc=Xc@Vk.T                          # PC scores (2n,K)
    sd_k=sc.std(0)
    A = sc/sd_k if whiten else sc
    # ridge regress targets on scores
    G=A.T@A+lam*len(A)*np.eye(K); Bm=np.linalg.solve(G, A.T@(Tz-Tz.mean(0)))           # (K,7)
    # min-norm c with Bm^T c = delta  ->  c = Bm (Bm^T Bm)^-1 delta
    c = Bm@np.linalg.solve(Bm.T@Bm, delta)
    if whiten: c = c/sd_k
    return Vk.T@c                       # (1280,) direction in resid space (per unit delta)
delta_lin = np.array([1,2,3,4,5,6,0.0])
for K in [30,60,100]:
    for wh in [False, True]:
        e = nat_pattern(delta_lin, K=K, whiten=wh)
        print(f'K={K} whiten={wh}: cos with saved dnat = {float(e@ing["dnat"]/np.linalg.norm(e)/np.linalg.norm(ing["dnat"])):.3f}  norm ratio {np.linalg.norm(e)/np.linalg.norm(ing["dnat"]):.3f}')
```