The split gives 9,270 exploration and 9,109 confirmation series. Before spending any forward passes, I'll compute simple baselines (naive, drift, damped drift) in the kernel on origin-6 windows of the exploration series. This is not running the model. It shows how persistent the trends in these series are and what MASE a trend-extrapolating forecast gets. I can then compare the model's behaviour against it, in particular whether it under-extrapolates trends or reverts to the mean.

```python
def mase_scale(ctx):
    d = np.abs(np.diff(ctx))
    return d.mean() if len(d)>0 else np.nan

def make_windows(df, ids, k):
    out=[]
    sub = df[df.item_id.isin(set(ids))]
    for iid, cat, hist, L in zip(sub.item_id, sub.category, sub.history, sub.length):
        if L-k < 6: continue
        ctx = np.asarray(hist[:L-k], float); tgt = np.asarray(hist[L-k:L-k+6], float)
        if len(tgt)<6: continue
        out.append((iid, cat, ctx, tgt))
    return out

W6 = make_windows(PRACTICE, EXPL, 6)
print(len(W6))
def eval_fc(W, fn):
    ms=[]; 
    for iid,cat,ctx,tgt in W:
        f = fn(ctx)
        sc = mase_scale(ctx)
        if sc==0 or np.isnan(sc): continue
        ms.append(np.mean(np.abs(tgt-f))/sc)
    return np.mean(ms), np.median(ms), len(ms)

naive = lambda c: np.repeat(c[-1],6)
def drift(c, damp=1.0, n=None):
    c_ = c if n is None else c[-n:]
    s = (c_[-1]-c_[0])/(len(c_)-1)
    steps = np.cumsum(damp**np.arange(1,7))
    return c[-1] + s*steps
print('naive', eval_fc(W6, naive))
print('drift full', eval_fc(W6, drift))
print('drift damp .9', eval_fc(W6, lambda c: drift(c,0.9)))
print('drift last 5', eval_fc(W6, lambda c: drift(c,1.0,5)))
print('drift last 10', eval_fc(W6, lambda c: drift(c,1.0,10)))
# how persistent: correlation between past slope and future slope in units of mean abs diff
ps=[];fs=[]
for iid,cat,ctx,tgt in W6:
    sc=mase_scale(ctx)
    if sc>0:
        ps.append((ctx[-1]-ctx[-6])/5/sc if len(ctx)>=6 else np.nan)
        fs.append((tgt[-1]-ctx[-1])/6/sc)
ps=np.array(ps);fs=np.array(fs)
ok=~np.isnan(ps)
print('past slope vs future slope: corr', np.corrcoef(ps[ok],fs[ok])[0,1], 'regress coef', np.polyfit(ps[ok],fs[ok],1), 'median fut slope', np.median(fs), 'mean fut slope', fs.mean())
```