The decline with origin is in the data itself, not in my edit. The continuation ratio of the actual 6-step drift to the context's mean drift falls steadily with origin: 1.78 at origin 6, 1.72 at 7, 1.59 at 8, 1.45 at 10 and about 1.3 at origins 11 to 13. A noise-free designed shift shows the same decline in gain (from -13% to about -6 to -8%). The original's own damping (slope about 0.45) and the edited model's extrapolation (about 1.4) are constant across origins.

There are two possible explanations, and they have opposite implications for the evaluation slice, which comes after origin 6:

- **Context-length effect.** Context at origin k is the series length minus k, so shorter contexts at later origins may simply mean less accumulated convexity.
- **Time-slice effect.** The most recent years may trend more strongly across the M4 series.

I'll separate them by comparing origins at a fixed context length, within the same 2,500 series, using the robust median ratio.

```python
ctxs = W15['ctx']
msk = (np.abs(d6)>0.3)&np.isfinite(Z6)
print('median ratio actual6/dall6 (|d6|>.3), by ctx bin (rows) and origin (cols):')
ob = [6,7,8,9,10,11,12,13]
print('        ', ob)
for a,b in [(17,22),(23,28),(29,34),(35,40),(41,46)]:
    row=[]
    for k in ob:
        m = msk&(orgs==k)&(ctxs>=a)&(ctxs<=b)
        row.append(f'{np.median(Z6[m]/d6[m]):.2f}({m.sum()})' if m.sum()>=60 else '  -   ')
    print(f'ctx {a}-{b}:', row)
print('\nCRPS gain (edited vs orig) by ctx bin (rows) and origin (cols):')
for a,b in [(17,22),(23,28),(29,34),(35,40),(41,46)]:
    row=[]
    for k in ob:
        m = (orgs==k)&(ctxs>=a)&(ctxs<=b)
        if m.sum()>=100:
            co = W15['y'] is not None and ql_win(np.where(W15['pos'][:,None,None], np.maximum(W15['qo'],0), W15['qo']), W15['y'])
            ce = ql_win(np.where(W15['pos'][:,None,None], np.maximum(W15['qe'],0), W15['qe']), W15['y'])
            row.append(f'{100*(ce[m].sum()/co[m].sum()-1):+.1f}({m.sum()})')
        else: row.append('  -   ')
    print(f'ctx {a}-{b}:', row)
# original's own forecast error scale by origin at fixed ctx (is the target period harder?): MAE of orig median in sigma units
print('\nmedian |Z6 - O6| (orig error, sigma units) by origin (ctx 23-34):', {k: round(float(np.median(np.abs(Z6-O6_)[(orgs==k)&(ctxs>=23)&(ctxs<=34)&np.isfinite(Z6)])),3) for k in ob})
print('median |d6| (context drift) by origin (ctx 23-34):', {k: round(float(np.median(np.abs(d6)[(orgs==k)&(ctxs>=23)&(ctxs<=34)])),3) for k in ob})
print('median |Z6| by origin (ctx 23-34):', {k: round(float(np.median(np.abs(Z6)[(orgs==k)&(ctxs>=23)&(ctxs<=34)&np.isfinite(Z6)])),3) for k in ob})
```