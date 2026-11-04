v3a on the same 20,000 windows tells me v3b-1 is not time-slice overfit relative to v3a. Per origin, v3b-1 vs v3a CRPS is 0.0975 vs 0.1013 (6), 0.0993 vs 0.1004 (7), 0.1025 vs 0.1012 (8), 0.0996 vs 0.0988 (9), 0.0957 vs 0.0949 (10), then slightly better again at 11 to 13. Overall it is 0.0973 vs 0.0979 in CRPS and 2.677 vs 2.712 in MASE, so it is equal or slightly better everywhere. The by-origin decline is a data property, not a flaw of v3b-1. I'll keep v3b-1 and restore it now.

MASE is dominated by very smooth series with large future moves, so I'll check whether the realized edit still under-extrapolates there. I'll restore best_3, then compute the dose-response of λ (up to 2) by volatility quintile on the origin-6/7 CONF windows, plus the share of MASE coming from each quintile.

```python
for nm in ['stacked_xf.19.ff0.weight','stacked_xf.19.ff1.weight']:
    w = np.load(f'/work/best_3/{nm}.npy'); save_edit(nm, torch.tensor(w, dtype=torch.float32))
chk = max(np.abs(load('stacked_xf.19.ff1.weight').numpy()-np.load('/work/best_3/stacked_xf.19.ff1.weight.npy')).max(), np.abs(load('stacked_xf.19.ff0.weight').numpy()-np.load('/work/best_3/stacked_xf.19.ff0.weight.npy')).max())
print('restored best_3, max diff', chk)
mk = (ctx>=13)
ve = np.quantile(vol[mk],[.2,.4,.6,.8]); vq = np.digitize(vol, ve)
lams3 = [0,0.5,1.0,1.25,1.5,2.0]
print('v3b1 vs orig, origin 6/7 windows ctx>=13 (ALL items): dose-response by vol quintile  CRPS% | MASE%  (rel lam=0)  + share of orig MASE sum')
tot_mase = (np.abs(y-qo[:,:,4]).mean(1)/scl)[mk].sum()
for k in range(5):
    m = mk&(vq==k)
    cur = lam_curve(W11, m, lams3)
    ms_share = (np.abs(y-qo[:,:,4]).mean(1)/scl)[m].sum()/tot_mase
    print(f'vol q{k} (<{ve[min(k,3)]:.3f}) n={m.sum():5d} mase-share {ms_share:.2f}: CRPS% ', [f'{100*(c/cur[0][1]-1):+.1f}' for _,c,_ in cur[1:]], '| MASE% ', [f'{100*(s/cur[0][2]-1):+.1f}' for _,_,s in cur[1:]])
# same by trend SNR and by |d6|
snr = np.abs(Fe[:,0]*6)/np.maximum(vol,1e-3)
se_ = np.quantile(snr[mk],[.2,.4,.6,.8]); sq = np.digitize(snr, se_)
for k in range(5):
    m = mk&(sq==k)
    cur = lam_curve(W11, m, lams3)
    print(f'SNR q{k} n={m.sum():5d}: CRPS% ', [f'{100*(c/cur[0][1]-1):+.1f}' for _,c,_ in cur[1:]], '| MASE% ', [f'{100*(s/cur[0][2]-1):+.1f}' for _,_,s in cur[1:]])
```