The profile reshaping does not help: a per-horizon correction made things worse (CRPS 0.11448 against 0.11282), and adding convexity does nothing. The realized horizon profile of v3b-1 is already right, so shape is exhausted.

One more look at where MASE comes from. MASE averages per-window errors in units of the history's typical change, so it can be dominated by a heavy tail of very smooth series with large future moves. I'll check how concentrated the v3b-1 MASE is, what those windows look like (smoothness, curvature, acceleration), and whether the edit under-extrapolates them. If a specific smooth-and-accelerating regime is under-corrected, that is a targetable failure.

```python
mase_w_b = np.abs(y-qb[:,:,4]).mean(1)/scl
mase_w_o = np.abs(y-qo[:,:,4]).mean(1)/scl
mm = m13
o_sort = np.argsort(-mase_w_b[mm]); vals = mase_w_b[mm][o_sort]; tot = vals.sum()
print('v3b1 MASE mean %.3f ; share of MASE sum from top 1%%: %.2f, top 5%%: %.2f, top 10%%: %.2f, top 25%%: %.2f' % (vals.mean(), vals[:int(.01*len(vals))].sum()/tot, vals[:int(.05*len(vals))].sum()/tot, vals[:int(.1*len(vals))].sum()/tot, vals[:int(.25*len(vals))].sum()/tot))
# features for the top-5% windows vs rest
idx_all = np.where(mm)[0]; top = idx_all[o_sort[:int(.05*len(vals))]]
u_feats = np.zeros((n,6))
for i,(s,k) in enumerate(zip(ids, org)):
    hs = np.asarray(hist[str(s)], float); L = len(hs)-k; c = hs[:L]; u = (c-c.mean())/(c.std() or 1.0); du = np.diff(u)
    h6 = min(6,L-1); h12 = min(12,L-1)
    sl_recent = (u[-1]-u[-1-h6])/h6; sl_prev = (u[-1-h6]-u[-1-min(2*h6,L-1)])/max(1,min(h6, L-1-h6))
    u_feats[i] = [np.std(du), np.abs(du).mean(), sl_recent, sl_prev, sl_recent-sl_prev, L]
volv = u_feats[:,0]
print('top5%% windows: median vol %.3f vs rest %.3f ; median ctx %d vs %d' % (np.median(volv[top]), np.median(volv[np.setdiff1d(idx_all, top)]), np.median(ctx[top]), np.median(ctx[np.setdiff1d(idx_all, top)])))
# for top windows: actual 6-step change vs v3b1 forecast change vs orig forecast change (sigma units), signed along trend direction
tr_dir = np.sign(dall[top])
act6 = Zh[top,5]*tr_dir; fb6 = Eh[top,5]*tr_dir; fo6 = Oh[top,5]*tr_dir
print('top5%%: median actual/ v3b1 / orig 6-step change along trend direction (sigma): %.2f / %.2f / %.2f ; share actual moved WITH trend: %.2f' % (np.median(act6), np.median(fb6), np.median(fo6), (act6>0).mean()))
print('  split top5%% by whether actual continued the trend (act6>0):')
for flag,lab in [(act6>0,'continued'),(act6<=0,'reversed')]:
    print('   %-9s n=%d  median act6 %.2f  v3b1 %.2f  MASE share of top: %.2f' % (lab, flag.sum(), np.median(act6[flag]), np.median(fb6[flag]), mase_w_b[top][flag].sum()/mase_w_b[top].sum()))
# how does MASE of top windows split between under-extrapolated (actual beyond forecast, trend side) and others
beyond = (act6 > fb6) & (act6>0)
print('top5%%: share with actual beyond v3b1 along trend: %.2f ; their MASE share of top: %.2f' % (beyond.mean(), mase_w_b[top][beyond].sum()/mase_w_b[top].sum()))
# lam dose-response restricted to windows whose vol is in the lowest decile (very smooth) and the 'accelerating' ones
acc = u_feats[:,4]*np.sign(dall)
for lab, msk in [('vol<5%ile', mm&(volv<np.quantile(volv[mm],.05))), ('vol<10%ile', mm&(volv<np.quantile(volv[mm],.10))), ('accelerating (recent slope>prev slope along trend), top30%', mm&(acc>np.quantile(acc[mm],.7)))]:
    row=[]
    for lam in [0,0.75,1.0,1.25,1.5,2.0]:
        q = qo + lam*(qb-qo); row.append(eval_q(q, msk))
    print(f'{lab} n={msk.sum()}: CRPS%', [f'{100*(r[0]/row[0][0]-1):+.1f}' for r in row[1:]], ' MASE%', [f'{100*(r[1]/row[0][1]-1):+.1f}' for r in row[1:]])
```