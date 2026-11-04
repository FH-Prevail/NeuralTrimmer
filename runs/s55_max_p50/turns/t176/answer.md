The x_n convention is verified: silu(ff0 · x_n) reproduces the saved MLP hidden state to 1e-6. Next is the learning-curve test, which uses no forward pass.

I'll take the 8,192 EXPL windows already captured (fwd_8 + fwd_9) and compute exact window targets from the histories: 6·dall, the original's own 6-step change O6, and the v3a target 0.65·(1.8·6·dall - O6). I'll fit a flip-symmetric ridge on [x_n, h] and report held-out R² (grouped by item) as a function of the number of training windows. If R² is still climbing at the largest size, more internals passes will pay off; if it has flattened, the limit is information and I'll stop pursuing this.

```python
import torch, time
def window_targets(items, origins, fq):
    n_ = len(items); out = np.zeros((n_,6)); last_=np.zeros(n_); sig_=np.zeros(n_)
    for i,(s,k) in enumerate(zip(items, origins)):
        hs = np.asarray(hist[str(s)], float); L = len(hs)-k; c = hs[:L]
        sd = c.std() or 1.0; u = (c-c.mean())/sd; last_[i]=c[-1]; sig_[i]=sd
        dall = (u[-1]-u[0])/(L-1)
        O6 = (fq[i,5,4]-c[-1])/sd
        out[i] = [6*dall, O6, 0.65*(1.8*6*dall-O6), (fq[i,2,4]-c[-1])/sd, (fq[i,0,4]-c[-1])/sd, L]
    return out
parts = []
for k in ['fwd_8','fwd_9']:
    mt = json.load(open(f'/work/{k}/meta.json'))
    g_ = np.load(f'/work/{k}/resid_19.npy'); a_ = np.load(f'/work/{k}/attn_out_19.npy'); h_ = np.load(f'/work/{k}/mlp_19.npy')
    xs_ = (g_+a_).astype(np.float64); rm_ = np.sqrt((xs_**2).mean(-1,keepdims=True)+1e-6)
    xn_ = ((xs_/rm_)*sc).astype(np.float32)
    fq_ = np.load(f'/work/{k}/forecast_q.npy').astype(float)
    tg = window_targets(mt['item_id'], mt['origin'], fq_)
    parts.append((np.concatenate([xn_, h_.astype(np.float32)], axis=-1), tg, np.array(mt['item_id'])))
XA = np.concatenate([p[0] for p in parts]); TG = np.concatenate([p[1] for p in parts]); IT = np.concatenate([p[2] for p in parts])
print('X', XA.shape, 'targets', TG.shape, ' L>=13 share', (TG[:,5]>=13).mean())
keep = TG[:,5]>=13
XA, TG, IT = XA[keep], TG[keep], IT[keep]
uit = np.unique(IT); rng = np.random.RandomState(0); perm = rng.permutation(len(uit)); fold_of = {it:i%4 for i,it in zip(range(len(uit)), uit[perm])}
fold = np.array([fold_of[i] for i in IT])
mu_scale = XA[:,0,:].std(0)+1e-6                    # feature scales (both flips ~ symmetric)
def fit_eval(trm, tem, targets, alphas, ntr=None):
    idx = np.where(trm)[0]
    if ntr is not None: idx = idx[:ntr]
    Xtr = np.concatenate([XA[idx,0,:], XA[idx,1,:]])/mu_scale
    Xt = torch.tensor(Xtr, dtype=torch.float32)
    G = (Xt.T@Xt).double()
    ev, V = torch.linalg.eigh(G)
    res = {}
    te = np.where(tem)[0]
    Xte0 = torch.tensor(XA[te,0,:]/mu_scale, dtype=torch.float32); Xte1 = torch.tensor(XA[te,1,:]/mu_scale, dtype=torch.float32)
    for nm, col in targets.items():
        ytr = torch.tensor(np.concatenate([TG[idx,col], -TG[idx,col]]), dtype=torch.float32)
        b = (Xt.T@ytr).double()
        Vb = V.T@b
        best = None
        for al in alphas:
            w = (V@(Vb/(ev+al))).float()
            pred = 0.5*((Xte0@w)-(Xte1@w)).numpy()
            yt = TG[te,col]; r2 = 1-((pred-yt)**2).sum()/((yt-yt.mean())**2).sum()
            if best is None or r2>best[0]: best=(r2,al)
        res[nm]=best
    return res
alphas = [30,100,300,1000,3000,10000]
targets = {'6dall':0, 'O6':1, 'T_v3a':2}
t0=time.time()
for ntr in [1000, 2000, 4000, None]:
    rr = []
    for f in range(4):
        r = fit_eval(fold!=f, fold==f, targets, alphas, ntr=ntr)
        rr.append(r)
    msg = {nm: (round(np.mean([r[nm][0] for r in rr]),3), [r[nm][1] for r in rr]) for nm in targets}
    print('ntrain windows', ntr if ntr else (fold!=0).sum(), msg, round(time.time()-t0))
```