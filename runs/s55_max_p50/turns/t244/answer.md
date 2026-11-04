λ=1.0 is the optimum for CRPS on confirmation windows at origins 6 and 7, and about 1.0-1.1 for MASE, so v4b's strength is right. The worst single windows are not harmless, though. The h=6 shift reaches 22 scale units, and the worst 1% of windows cost about 15% of the total gain. I'll run three offline diagnostics on the confirmation windows:
1. A calibration check on shift size, binning windows by the applied shift and comparing it with the shift the data would have wanted, to see whether large shifts overshoot.
2. A per-horizon optimum strength λ_h, to see whether the shift's profile over the horizon is off.
3. An oracle clip of the shift at c scale units, to see how much capping extremes could be worth at all.

```python
# Calibration of the applied shift vs needed shift by magnitude bins; per-horizon optimal lambda; oracle clipping of extreme shifts.
last = np.zeros(len(ids))
for i,(s,k) in enumerate(zip(ids, origin)):
    h_ = PR.loc[s,'history']; last[i] = h_[len(h_)-k-1]
need = (y - qo[:,:,4])/scale[:,None]          # needed median shift (scale units), per h
print('--- calibration: bins of applied shift at h=6 (CONF, origin 6/7) ---')
mk = conf
s6 = sh[:,5]
edges = [-30,-10,-6,-3,-1,1,3,6,10,14,30]
print('bin | n | mean applied | mean needed(median-based) | ratio(mean) | median needed | mean needed after-clip')
for lo,hi in zip(edges[:-1],edges[1:]):
    b = mk&(s6>=lo)&(s6<hi)
    if b.sum()<10: continue
    ap = s6[b]; nd = need[b,5]
    print(f'[{lo},{hi}) n={b.sum():4d} applied {ap.mean():6.2f} needed {nd.mean():6.2f} ratio {nd.mean()/ap.mean():5.2f} med_needed {np.median(nd):6.2f}')
print('--- per-horizon optimal lambda (CONF) via CRPS on that horizon ---')
taus = np.arange(1,10)/10
def qlh(q,yh): 
    e = yh[:,None]-q; return (2*np.abs(e*((e<=0)-taus))).mean(axis=1)
for h in range(6):
    res=[]
    for lam in (0.6,0.8,1.0,1.2,1.4,1.6):
        qq = qo[:,h,:]+lam*(qe[:,h,:]-qo[:,h,:]); res.append(qlh(qq,y[:,h])[conf].sum()/a[conf].sum()*6)
    print('h',h+1,'crps by lam', np.round(res,4), ' argmin lam', (0.6,0.8,1.0,1.2,1.4,1.6)[int(np.argmin(res))])
print('--- oracle clipping of the h-profile shift (scale units, applied as clip of the shift at h=6 scaled) ---')
base = ql(qq:=qe, y)[conf].sum()/a[conf].sum()
print('edited CONF crps', round(base,5))
for c in (6,8,10,12,15):
    f = np.clip(s6,-c,c)/np.where(np.abs(s6)<1e-9,1,s6)       # per-window factor <=1
    f = np.minimum(f,1.0)
    qq = qo + f[:,None,None]*(qe-qo); lq = ql(qq,y); mm = mase_w(qq,y,scale)
    print('clip',c,'frac windows clipped', round(float((f<1).mean()),4), 'CONF crps', round(lq[conf].sum()/a[conf].sum(),5), 'mase', round(mm[conf].mean(),4), ' (edited mase', round(mase_w(qe,y,scale)[conf].mean(),4),')')
```