The identity holds to 1.2e-4, so `x_n` and `rms_o` are trustworthy for these 12,288 windows. Next I'll compute the exact context features and the original model's own forecast changes (sigma units) for the same windows and run a learning-curve test of the decode. The question is how much held-out R² of reading T = 6·dall and O6 from x_n improves with more training windows. That decides whether collecting more internals windows is worth it. The test set is the fwd_2 confirm windows with context ≥ 13, and the targets are RMS-scaled exactly as in v3a.

```python
# Features for decode windows + learning curve of ridge decode (target RMS-scaled as in v3a); train EXPL, test CONF(fwd_2)
fq = np.concatenate([np.asarray(P[k]['forecast_q']) for k in [2,8,9]]).astype(np.float64)
Yd = np.concatenate([np.asarray(P[k]['y']) for k in [2,8,9]])
ctx_d = [hist[i][:len(hist[i])-o] for i,o in zip(D.item, D.origin)]
assert all(len(c)==L for c,L in zip(ctx_d, D.L))
FD = pd.DataFrame([feat2(c) if len(c)>=6 else {} for c in ctx_d]).fillna(0.0)
sdd = np.array([c.std() for c in ctx_d]); lastd=np.array([c[-1] for c in ctx_d])
for j in range(6): FD[f'O{j+1}'] = (fq[:,j,4]-lastd)/np.where(sdd>0,sdd,1)
FD['dall6'] = 6*FD['dall']
FD['mnmx']=FD['mn']-FD['mx']; FD['fu']=FD['fracup']-0.5
rms_ref = float(ing['rms_ref'])
def ridge_fit(X, t, lam):
    # X (n,1280), t (n,) ; solve (X'X+lam I) w = X' t
    G = X.T@X; G[np.diag_indices_from(G)] += lam
    return np.linalg.solve(G, X.T@t)
def stack(idx, target_odd):
    # stack flip0 (target) and flip1 (-target for odd targets)
    X = np.concatenate([XN[idx,0,:], XN[idx,1,:]]).astype(np.float64)
    sc = np.concatenate([RMS[idx,0], RMS[idx,1]])/rms_ref
    t0_ = target_odd[idx]; t = np.concatenate([t0_, -t0_])*sc
    return X, t, sc
tr_all = np.where((D.split=='EXPL')&(D.L>=13))[0]
te = np.where((D.split=='CONF')&(D.L>=13))[0]
print('train n', len(tr_all), 'test n', len(te))
rng_ = np.random.default_rng(0)
res=[]
for tname in ['dall6','O6','d1','o10','o32']:
    tgt_all = FD[tname].values
    for frac in [0.25,0.5,1.0]:
        idx = rng_.permutation(tr_all)[:int(frac*len(tr_all))]
        X,t,sc = stack(idx, tgt_all)
        Xte,tte,scte = stack(te, tgt_all)
        for lam in [1e1, 1e2, 1e3]:
            w = ridge_fit(X,t,lam)
            pred = (Xte@w)/scte          # back to unscaled T units
            T_te = np.concatenate([tgt_all[te], -tgt_all[te]])
            r2 = 1-((T_te-pred)**2).sum()/((T_te-T_te.mean())**2).sum()
            res.append((tname, frac, lam, round(r2,3)))
df=pd.DataFrame(res, columns=['target','frac','lam','R2_conf']); print(df.pivot_table(index=['target','lam'], columns='frac', values='R2_conf').to_string())
```