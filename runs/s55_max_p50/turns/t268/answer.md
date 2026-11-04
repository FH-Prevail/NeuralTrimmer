The learning curve is flattening: 5.4k windows give -16.6%, 10.8k give -17.6%, 16.2k give -18.0% and 21.6k give -18.1%. So the data collection has done its job and the final fit on all available training items should land near -18.2%. Clipping the label target at the 5th/95th percentiles is as good as any (p1/p99 is equal, tighter is worse). The strength optimum is sharp, around λ ≈ 0.85, and over-shooting is costly (λ = 1.2 gives -14.4%), so the final strength must be calibrated with real forward passes.

Two things matter for the real evaluation, which runs at origin 0 with full-length contexts. First, the needed drift continuation fell with origin (strongest at origins 6-7), so training on later origins may dilute the calibration. Second, the evaluation has more long contexts than my windows. I'll test origin-restricted and origin-weighted training, and context-length reweighting of both the fit and the validation metrics to the evaluation mix.

```python
# Weighted decode variants: origin restriction/weights and eval-like context-length weights; report plain and eval-mix VAL metrics.
bins_L = [(13,20,.31),(21,32,.32),(33,48,.27),(49,60,.10),(61,10**6,.014)]
def len_weights(idx):
    Lc = W6.L.values[idx]; w = np.zeros(len(idx))
    for lo,hi,p in bins_L:
        mb = (Lc>=lo)&(Lc<=hi)
        if mb.sum(): w[mb] = p/mb.sum()
    return w*len(idx)/w.sum()
def eval_sim_w(idx, qq, w):
    yy = Y6[idx]; scl = madraw6[idx]; q0 = Q6[idx]; l0 = ql(q0,yy); l1 = ql(qq,yy); m0 = mase_w(q0,yy,scl); m1 = mase_w(qq,yy,scl)
    return round(100*((w*l1).sum()/(w*l0).sum()-1),2), round(100*((w*m1).sum()/(w*m0).sum()-1),2)
wv = len_weights(vi)
org_tr = W6.origin.values[tr_idx]
def fit_weighted(S, nu, w_win):
    wr = torch.from_numpy(np.repeat(w_win,2).astype(np.float32)).sqrt()[:,None]
    Xw = Xt*wr; tw = targ_rows(S)*wr[:,0]
    Gw = (Xw.T@Xw).double()/float((wr**2).sum()); bw = (Xw.T@tw).double()/float((wr**2).sum())
    return torch.linalg.solve(Gw+nu*torch.diag(Gw).mean()*torch.eye(2560,dtype=torch.double), bw).float().numpy()
def report(name, beta):
    Sh = decode_val(beta); full = np.zeros(n6); full[vi]=Sh; out=[]
    for lam in (0.7,0.8,0.9,1.0):
        qq = sim_eval(vi, full, lam); out.append((lam,)+eval_sim(vi,qq)[:2]+eval_sim_w(vi,qq,wv))
    print(name, ' | '.join(f'lam{o[0]}: plain {o[1]}/{o[2]} mix {o[3]}/{o[4]}' for o in out))
nu=0.03
w_eq = np.ones(len(tr_idx)); report('all origins, equal      ', fit_weighted(sstar_c, nu, w_eq))
w_o67 = (org_tr<=7).astype(float)+1e-9; report('origins 6-7 only        ', fit_weighted(sstar_c, nu, w_o67))
w_oq = np.where(org_tr<=7,1.0,np.where(org_tr<=9,0.5,0.25)); report('origin weights 1/.5/.25 ', fit_weighted(sstar_c, nu, w_oq))
w_len = len_weights(tr_idx); report('eval-mix length weights ', fit_weighted(sstar_c, nu, w_len))
report('origin w + length weights', fit_weighted(sstar_c, nu, w_len*w_oq))
```