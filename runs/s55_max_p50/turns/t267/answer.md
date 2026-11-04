Pure label distillation (a = 1) now beats the mix on the validation items, with CRPS -18.1% and MASE -20.15%, against -17.5%/-19.8% for the v4b decoder in the same simulator. That is a reversal of what the 17k-window learning curve suggested, so the extra data is changing the picture. The best strength is at the lower edge of my grid (λ ≤ 0.8). The shifts are over-scaled for the pinball loss, which targets the conditional median, and the needed shift is right-skewed. I'll extend the λ grid down to 0.5 and test how tightly the label target should be clipped (percentiles 1/99 to 20/80), which shifts the target toward a median-like regression. I'll also run a learning curve on subsets of the training windows to see whether still more data would pay.

```python
# a=1: clip-level variants and extended lambda grid; learning curve with window subsets.
lams2 = (0.5,0.6,0.7,0.8,0.9,1.0,1.2,1.4,1.6,1.8,2.0)
def run_cfg(S, nu, Gm=None, Xm=None, rows=None):
    if rows is None:
        Gx, bx = G, (Xt.T@targ_rows(S)).double()/len(Xt)
    else:
        Xs = Xt[rows]; Gx = (Xs.T@Xs).double()/len(Xs); tt = targ_rows(S)[rows]; bx = (Xs.T@tt).double()/len(Xs)
    beta = torch.linalg.solve(Gx+nu*torch.diag(Gx).mean()*torch.eye(2560,dtype=torch.double), bx).float().numpy()
    Sh = decode_val(beta); full = np.zeros(n6); full[vi]=Sh
    outs = [(lam,)+eval_sim(vi, sim_eval(vi, full, lam)) for lam in lams2]
    return beta, Sh, outs
print('--- clip variants (a=1) ---')
for (pl,ph) in ((1,99),(5,95),(10,90),(20,80)):
    lo_,hi_ = np.percentile(sstar[trn],[pl,ph]); S1 = np.clip(sstar, lo_, hi_)
    for nu in (0.03,0.1):
        beta,Sh,outs = run_cfg(S1, nu); b_ = min(outs,key=lambda r:r[1])
        print(f'clip p{pl}/p{ph} nu {nu}: best lam {b_[0]} -> crps {b_[1]} mase {b_[2]} | at lam: ' + ' '.join(f'{o[0]}:{o[1]}' for o in outs[::2]))
print('--- learning curve (a=1, clip p5/95, nu .03) ---')
S1 = sstar_c
rng = np.random.RandomState(0)
for frac in (0.25,0.5,0.75):
    sub = np.sort(rng.choice(len(tr_idx), size=int(frac*len(tr_idx)), replace=False))
    rows = np.sort(np.r_[2*sub,2*sub+1])
    beta,Sh,outs = run_cfg(S1, 0.03, rows=rows); b_ = min(outs,key=lambda r:r[1])
    print(f'frac {frac} (n windows {len(sub)}): best lam {b_[0]} crps {b_[1]} mase {b_[2]}')
beta,Sh,outs = run_cfg(S1, 0.03); b_ = min(outs,key=lambda r:r[1]); print(f'frac 1.0 (n {len(tr_idx)}): best lam {b_[0]} crps {b_[1]} mase {b_[2]} | ' + ' '.join(f'{o[0]}:{o[1]}' for o in outs))
```