The M4 published benchmarks don't pin down the evaluation slice. My practice naive MASE (4.6-4.8) is higher than the published test number (3.97), but that is plausibly because origin-0 MASE denominators include the strongly trending last years. The Theta-like to naive ratio is 0.83 here against 0.85 published, which is consistent. The gain at the evaluation slice should lie between the origin-6 gain (-15%) and the later-origin gains (-6%), and λ is flat near 1, so I'll leave the strength alone.

The remaining improvement with solid expected value is a cleaner decode. One thing I haven't tested is whether information is lost between layers. fwd_2 captured all layers for 4,096 windows, so I can test offline whether decoding from layer 18's MLP input in addition to layer 19's gives a materially better R² for the same targets. If it does, a two-layer design is worth building; if not, decoder variance is the only lever left.

```python
mt2 = json.load(open('/work/fwd_2/meta.json'))
print('fwd_2 windows', len(mt2['item_id']), ' unique items', len(set(mt2['item_id'])), ' origins', sorted(set(mt2['origin']))[:8], ' ctx range', min(mt2['context_length']), max(mt2['context_length']))
def xn_layer(k, l):
    g_ = np.load(f'/work/{k}/resid_{l}.npy'); a_ = np.load(f'/work/{k}/attn_out_{l}.npy'); h_ = np.load(f'/work/{k}/mlp_{l}.npy')
    xs_ = (g_+a_).astype(np.float64); rm_ = np.sqrt((xs_**2).mean(-1,keepdims=True)+1e-6)
    scl_l = load_original(f'stacked_xf.{l}.pre_ff_ln.scale').numpy()
    return ((xs_/rm_)*scl_l).astype(np.float32), h_.astype(np.float32)
fq2 = np.load('/work/fwd_2/forecast_q.npy').astype(float)
tg2 = window_targets(mt2['item_id'], mt2['origin'], fq2)
keep2 = tg2[:,5]>=13
IT2 = np.array(mt2['item_id'])[keep2]; TG2 = tg2[keep2]
uit2 = np.unique(IT2); perm2 = np.random.RandomState(1).permutation(len(uit2)); fo2 = {it:i%4 for i,it in zip(range(len(uit2)), uit2[perm2])}
fold2 = np.array([fo2[i] for i in IT2])
blocks = {}
for l in [16,17,18,19]:
    xn_, h_ = xn_layer('fwd_2', l)
    blocks[l] = np.concatenate([xn_, h_], axis=-1)[keep2]          # (n,2,2560)
    print('layer', l, blocks[l].shape)
def cv_r2(feat_layers, target_col, alphas=(100,300,1000,3000,10000)):
    X_ = np.concatenate([blocks[l] for l in feat_layers], axis=-1)
    sc_ = X_[:,0,:].std(0)+1e-6
    out = []
    for f in range(4):
        tr_ = np.where(fold2!=f)[0]; te_ = np.where(fold2==f)[0]
        Xt = torch.tensor(np.concatenate([X_[tr_,0,:], X_[tr_,1,:]])/sc_, dtype=torch.float32)
        G = (Xt.T@Xt).double(); ev, V = torch.linalg.eigh(G)
        yt_ = torch.tensor(np.concatenate([TG2[tr_,target_col], -TG2[tr_,target_col]]), dtype=torch.float32)
        Vb = V.T@(Xt.T@yt_).double()
        X0 = torch.tensor(X_[te_,0,:]/sc_, dtype=torch.float32); X1 = torch.tensor(X_[te_,1,:]/sc_, dtype=torch.float32)
        best=-9
        for al in alphas:
            w = (V@(Vb/(ev+al))).float(); pred = 0.5*((X0@w)-(X1@w)).numpy(); yt = TG2[te_,target_col]
            best = max(best, 1-((pred-yt)**2).sum()/((yt-yt.mean())**2).sum())
        out.append(best)
    return np.mean(out)
t0=time.time()
for tname, col in [('6dall',0),('O6',1),('T_v3a',2)]:
    res = {str(cfg): round(cv_r2(cfg, col),3) for cfg in [[19],[18],[17],[18,19],[17,18,19],[16,17,18,19]]}
    print(tname, res, round(time.time()-t0))
```