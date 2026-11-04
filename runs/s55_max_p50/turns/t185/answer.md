This is the most important result since the handoff. On series of length 30 to 50, the edit's gain depends strongly on the time slice of the window:

| Origin | CRPS gain |
|---|---|
| 6 | -15.1% |
| 7 | -10.0% |
| 8-13 | about -4% to -7% |

All my design, tuning and CONF checks used origins 6 and 7, so my headline -14 to -17% is optimistic for other slices. The evaluation window lies immediately after origin 6's slice (origin 6 forecasts the last six years of each history), so the truth is probably between -6% and -15%.

I need to know whether this is intrinsic to the data or a flaw of my edit. I'll compute, per origin on the same 2,500 series, the continuation ratio of the actual 6-step drift to the whole-context drift. I'll also compute the optimal strength λ of the edit and the gain a noise-free designed shift would give.

```python
o15, e15 = lf2(15,'original'), lf2(15,'edited')
W15 = prep(o15, e15)
W15['sig'] = np.where(W15['sig']==0, 1.0, W15['sig'])
orgs = W15['org']; 
Z6 = (W15['y'][:,5]-W15['last'])/W15['sig']
O6_ = (W15['qo'][:,5,4]-W15['last'])/W15['sig']; E6_ = (W15['qe'][:,5,4]-W15['last'])/W15['sig']
d6 = 6*W15['dall']
print('origin | n | median ratio actual6/dall6 (|d6|>.3) | slope(actual on d6) | slope(orig O6 on d6) | slope(edited on d6) | lam_opt(CRPS) | CRPS orig/edited/exact-designed')
Tex15 = 0.65*(1.8*d6 - O6_)
for k in sorted(set(orgs)):
    m = orgs==k
    mm = m & (np.abs(d6)>0.3)
    rat = np.median(Z6[mm]/d6[mm])
    sl_a = (Z6[m]*d6[m]).sum()/(d6[m]**2).sum(); sl_o = (O6_[m]*d6[m]).sum()/(d6[m]**2).sum(); sl_e = (E6_[m]*d6[m]).sum()/(d6[m]**2).sum()
    cur = lam_curve(W15, m, [0,0.25,0.5,0.75,1.0,1.25,1.5])
    crs = [c for _,c,_ in cur]; lam_o = [l for l,_,_ in cur][int(np.argmin(crs))]
    ex = exact_shift_eval(W15, m, 1.0, Tex15)
    print(f'{k:2d} | {m.sum()} | {rat:.2f} | {sl_a:.2f} | {sl_o:.2f} | {sl_e:.2f} | {lam_o} | {crs[0]:.4f} / {crs[4]:.4f} ({100*(crs[4]/crs[0]-1):+.1f}%) / exact {ex[0]:.4f} ({100*(ex[0]/crs[0]-1):+.1f}%)')
# time-pattern of actual 6-step drift magnitude (is the target slice systematically more trending?)
print('mean |Z6| by origin:', {int(k): round(float(np.abs(Z6[orgs==k]).mean()),3) for k in sorted(set(orgs))})
print('mean sign(Z6) (share of up-moves):', {int(k): round(float((Z6[orgs==k]>0).mean()),3) for k in sorted(set(orgs))})
print('mean |d6| by origin:', {int(k): round(float(np.abs(d6[orgs==k]).mean()),3) for k in sorted(set(orgs))})
```