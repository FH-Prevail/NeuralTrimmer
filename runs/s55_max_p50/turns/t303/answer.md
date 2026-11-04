The builder reproduces the installed v5 lam .85 edit exactly (differences about 1e-7), so I can now create variants with real weights. Before using passes on those, I want to put the learned readout into plain terms for the report. I'm checking whether the decoded 6-step shift is well described by a feedback formula, shift ≈ a·(c·6·drift − own 6-step forecast change), and how concentrated the readout is over input dimensions and MLP neurons.

```python
W6 = pd.read_pickle('/work/W_v6.pkl'); cs6 = np.load('/work/ctxstats_v6.npy'); rmso6 = np.load('/work/rmso_v6.npy')
q6 = np.load('/work/QY_v6.npz'); Q6 = q6['Q'].astype(np.float64); Y6 = q6['Y'].astype(np.float64)
print(W6.dtypes.to_dict()); print(cs6[:3])
it = W6['item'].astype(str).values; og = W6['origin'].values
hmap = {r.item_id: np.asarray(r.history, float) for r in PRACTICE.itertuples()}
last6 = np.zeros(len(W6)); sd6 = np.zeros(len(W6)); dall6 = np.zeros(len(W6)); vol6 = np.zeros(len(W6))
for j,(a,k) in enumerate(zip(it,og)):
    h = hmap[a]; c = h[:len(h)-k]; sdv = c.std(); u=(c-c.mean())/sdv
    last6[j]=c[-1]; sd6[j]=sdv; dall6[j]=(u[-1]-u[0])/(len(u)-1); vol6[j]=np.diff(u).std()
print('ctxstats col check (corr with sd6, last6):', [round(np.corrcoef(cs6[:,c], sd6)[0,1],3) for c in range(4)], [round(np.corrcoef(cs6[:,c], last6)[0,1],3) for c in range(4)])
X6 = np.load('/work/X_v6.npy', mmap_mode='r')
bu = np.load('/work/beta_v5_unscaled.npy').astype(np.float64)
K_, rr = 0.7461263157894737, 0.715
n6 = len(W6); z = np.zeros((n6,2))
for s0 in range(0,n6,8000):
    blk = np.asarray(X6[s0:s0+8000], dtype=np.float32)
    z[s0:s0+8000,0] = blk[:,0,:]@bu.astype(np.float32); z[s0:s0+8000,1] = blk[:,1,:]@bu.astype(np.float32)
S6 = K_*rr*0.5*(z[:,0]/rmso6[:,0] - z[:,1]/rmso6[:,1])        # decoded 6-step shift in sigma units (before lam .85)
O6 = (Q6[:,5,4]-last6)/sd6; D6 = 6*dall6; Yc = (Y6[:,5]-last6)/sd6
okw = (W6['L'].values>=13)
print('S6 (before lam) quantiles:', np.round(np.quantile(S6[okw],[.05,.25,.5,.75,.95]),2))
A = np.c_[D6, O6, np.ones(n6)]
for name,msk in [('all',okw),('hold',okw&W6['hold'].values)]:
    coef,res,_,_ = np.linalg.lstsq(A[msk], S6[msk], rcond=None); pr = A[msk]@coef
    print(name, 'S6 ~ a*6dall + b*O6 + c :', np.round(coef,3), ' R2', round(1-np.var(S6[msk]-pr)/np.var(S6[msk]),3))
A2 = np.c_[D6, O6, D6*vol6, D6*np.exp(-vol6/0.35), np.ones(n6)]
coef2,_,_,_ = np.linalg.lstsq(A2[okw], S6[okw], rcond=None); pr2=A2[okw]@coef2
print('with vol-gated drift terms:', np.round(coef2,3), ' R2', round(1-np.var(S6[okw]-pr2)/np.var(S6[okw]),3))
```