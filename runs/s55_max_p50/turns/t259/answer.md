The decoder file matches the edit exactly: `rho_x` and `beta_full` are `beta_mix` × mult/conv with zero difference. The MLP-19 output scale varies by about 33% across windows (mean 0.78 against the reference 0.715), so the post-FF RMSNorm dilution really does matter for converting a decoded shift into a realized one. Some contexts are constant (sd = 0) and will be excluded from fitting. Now I'll calibrate the simulator on the windows that appear in both fwd_26 and the dataset. The designed shift is T = rms_ref · ½(p₀/ro₀ − p₁/ro₁), and I'll regress the realized v4b median shift per horizon on it. Then I'll compare the simulated and real CRPS/MASE changes on those windows to check that the simulator is trustworthy.

```python
# Calibrate sim: realized v4b shift (fwd_26) vs designed T from decode p_old and rms_o; compare sim vs real CRPS/MASE on common windows.
rms_ref = 0.715
valid = sd6>0
print('zero-sd windows', int((~valid).sum()))
T_old = rms_ref*0.5*(p_old[:,0]/ro[:,0] - p_old[:,1]/ro[:,1])          # designed 6-step shift (sigma units) of v4b before mult/conv
key6 = {(s,int(o)):i for i,(s,o) in enumerate(zip(W6.item_s.values,W6.origin.values))}
idx26 = np.array([key6.get((s,int(o)),-1) for s,o in zip(ids,origin)])
cm = idx26>=0; print('fwd_26 windows in W6:', int(cm.sum()), ' of', len(ids))
j6 = idx26[cm]
real_sh = (qe[cm][:,:,4]-qo[cm][:,:,4])/sd6[j6][:,None]       # realized median shift in sigma units (n,6)
Tn = T_old[j6]
print('corr per h:', [round(np.corrcoef(Tn, real_sh[:,h])[0,1],3) for h in range(6)])
sl = [(Tn@real_sh[:,h])/(Tn@Tn) for h in range(6)]; print('slope per h (no intercept):', np.round(sl,3))
sl6 = sl[5]; prof = np.array(sl)/sl6; print('profile rel. to h=6:', np.round(prof,3))
# sim of quantile translation with slope_h*T on common windows; compare to real
def sim_forecast(Qo, sdv, T, slopes, lam=1.0):
    return Qo + (lam*sdv[:,None,None])*(np.asarray(slopes)[None,:,None]*T[:,None,None])
qo_c = qo[cm]; y_c = y[cm]; a_c = a[cm]; sc_c = scale[cm]
qs = sim_forecast(qo_c, sd6[j6], Tn, sl)
def metrics(q, yy, aa, scl): 
    lq = ql(q,yy); return lq.sum()/aa.sum(), mase_w(q,yy,scl).mean()
cr0,ms0 = metrics(qo_c,y_c,a_c,sc_c); crS,msS = metrics(qs,y_c,a_c,sc_c); crR,msR = metrics(qe[cm],y_c,a_c,sc_c)
print(f'common windows n={cm.sum()}: orig crps {cr0:.5f} mase {ms0:.3f} | real v4b crps {crR:.5f} ({100*(crR/cr0-1):.2f}%) mase {msR:.3f} ({100*(msR/ms0-1):.2f}%) | sim crps {crS:.5f} ({100*(crS/cr0-1):.2f}%) mase {msS:.3f} ({100*(msS/ms0-1):.2f}%)')
cc = conf[cm]
cr0c,ms0c = metrics(qo_c[cc],y_c[cc],a_c[cc],sc_c[cc]); crSc,msSc = metrics(qs[cc],y_c[cc],a_c[cc],sc_c[cc]); crRc,msRc = metrics(qe[cm][cc],y_c[cc],a_c[cc],sc_c[cc])
print(f'  CONF part n={cc.sum()}: real {100*(crRc/cr0c-1):.2f}% / {100*(msRc/ms0c-1):.2f}%  sim {100*(crSc/cr0c-1):.2f}% / {100*(msSc/ms0c-1):.2f}%')
```