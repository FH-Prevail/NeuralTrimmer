The learning curve is flat (R² for 6·dall: 0.926 at 25% of the data and 0.933 at 100%), so more internals windows would not improve the decode. The limit is what layer 19's input represents. The model's own change O6 is the weak link (R² ≈ 0.78), and the last move d1 reads at only 0.65.

Since the pipeline averages the two flips, the decode noise partly cancels, which the stacked R² above doesn't show. So I'll fit the combination weights on out-of-fold decoded features, which are what the network could actually supply, rather than on exact features, and so account for the noise automatically. The plan:

1. Decode each candidate feature separately (ridge, item-grouped out-of-fold on EXPL), including a few gated products such as dall6·vol, and report held-out R² for each.
2. Fit a Huber level-2 combination on the flip-averaged decoded values.
3. Evaluate the CRPS gain by translating the original fan, both out-of-fold on EXPL and on CONF, against a v3a-style baseline (a·(c·dall6 − O6)).

```python
# Stacked design: first-level ridge decodes (OOF on EXPL, full-fit -> CONF), level-2 Huber on flip-averaged decoded features
from sklearn.linear_model import HuberRegressor
FD['s5']=6*FD['o5']; FD['s10']=6*FD['o10']; FD['s32']=6*FD['o32']; FD['curv6']=6*FD['curv']
FD['lnLc']=np.log(D.L.values)-3.4
base_t = ['dall6','O6','s10']
for g in ['vol','lnLc','mad']:
    for b in base_t: FD[f'{b}*{g}']=FD[b]*FD[g]
tnames = ['dall6','s5','s10','s32','curv6','d1','d2','d3','last5','lev','mnmx','fu','O6','O3','O1'] + [f'{b}*{g}' for g in ['vol','lnLc','mad'] for b in base_t]
Tm = FD[tnames].values            # (n_windows, m)
okw = (D.L.values>=13)
ex_idx = np.where((D.split=='EXPL').values & okw)[0]; cf_idx = np.where((D.split=='CONF').values & okw)[0]
def stackXT(idx):
    X = np.concatenate([XN[idx,0,:], XN[idx,1,:]]).astype(np.float64)
    sc = np.concatenate([RMS[idx,0], RMS[idx,1]])/rms_ref
    T0 = Tm[idx]; T = np.concatenate([T0, -T0])*sc[:,None]    # all targets odd in flip (even-gated products are odd too: odd*even)
    return X, T, sc
lam=100.0
grp_d = pd.factorize(D.item.values)[0]
# OOF decodes on EXPL windows
oof = np.zeros((len(ex_idx), len(tnames)))   # flip-averaged decoded values in unscaled units
gk = GroupKFold(n_splits=5)
for tr,tt in gk.split(ex_idx, groups=grp_d[ex_idx]):
    X,T,sc = stackXT(ex_idx[tr]); G=X.T@X; G[np.diag_indices_from(G)]+=lam; Wd=np.linalg.solve(G, X.T@T)
    for f,sgn in [(0,1),(1,-1)]:
        Xt = XN[ex_idx[tt],f,:].astype(np.float64); sct = RMS[ex_idx[tt],f]/rms_ref
        oof[tt] += 0.5*sgn*(Xt@Wd)/sct[:,None]
X,T,sc = stackXT(ex_idx); G=X.T@X; G[np.diag_indices_from(G)]+=lam; Wfull=np.linalg.solve(G, X.T@T)
cfp = np.zeros((len(cf_idx), len(tnames)))
for f,sgn in [(0,1),(1,-1)]:
    Xt = XN[cf_idx,f,:].astype(np.float64); sct = RMS[cf_idx,f]/rms_ref
    cfp += 0.5*sgn*(Xt@Wfull)/sct[:,None]
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
tab = pd.DataFrame({'target':tnames,
    'R2_oof_EXPL':[r2(Tm[ex_idx,j],oof[:,j]) for j in range(len(tnames))],
    'R2_CONF':[r2(Tm[cf_idx,j],cfp[:,j]) for j in range(len(tnames))]})
print(tab.round(3).to_string())
```