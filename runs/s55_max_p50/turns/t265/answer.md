`curv6` is exactly 6 × (OLS slope of the last 6 values − OLS slope of the 6 values before that), a coefficient pattern with zero residual. Now I can build all 30 exact features for all 40k windows with verified definitions and check them against F_v4 on the 17.8k old windows. Then I'll compute the label-optimal rigid shift s* on the realized horizon profile, fit the oracle on the exploration items, and evaluate it in the simulator on the validation items (md5 500-749, origins 6 and 7) next to the v4b decoder.

```python
# Build exact features (30 cols) for all windows; s*; oracle fit (md5<500); sim on VAL for v4b-decode and oracle.
def slope6(v): 
    t = np.arange(len(v)) - (len(v)-1)/2; return 6*(t@(v-v.mean()))/(t@t)
base_names = ['dall6','s5','s10','s32','curv6','d1','d2','d3','last5','lev','mnmx','O6','O3','O1','fu','vol','lnLc','mad','dn','hL']
FE = np.zeros((n6, len(base_names)))
madraw6 = np.zeros(n6)
for i,(s,o) in enumerate(zip(W6.item_s.values, W6.origin.values)):
    h_=hist.loc[s]; c=h_[:len(h_)-int(o)]; L=len(c); sd_=c.std()
    madraw6[i]=np.mean(np.abs(np.diff(c)))
    if sd_<=0: continue
    u=(c-c.mean())/sd_; du=np.diff(u); mad_=np.mean(np.abs(du))
    FE[i] = [6*du.mean(), slope6(u[-5:]), slope6(u[-10:]), slope6(u[-32:]), slope6(u[-6:])-slope6(u[-12:-6]), du[-1],du[-2],du[-3], 6*du[-5:].mean(), u[-1],
             2*(u[-1]-u.min())/(u.max()-u.min())-1, (Q6[i,5,4]-c[-1])/sd_, (Q6[i,2,4]-c[-1])/sd_, (Q6[i,0,4]-c[-1])/sd_, np.sign(du).mean(),
             du.std(), np.log(L/25), mad_, abs(du.mean())/mad_ if mad_>0 else 0.0, max(0.0, np.log(L/40))]
FEd = pd.DataFrame(FE, columns=base_names)
for b in ('dall6','O6','s10'):
    for g in ('vol','lnLc','mad','hL','dn'): FEd[f'{b}*{g}'] = FEd[b]*FEd[g]
cols30 = ix['cols30']
chk = {c: float(np.abs(FEd[c].values[:17822]-F4[c].values).max()) for c in cols30}
print('max abs err vs F_v4 (v4 windows):', {k:round(v,4) for k,v in chk.items() if v>1e-3})
# label-optimal shift s* on realized profile
pi = np.array([0.124,0.282,0.46,0.66,0.83,1.0])
R = (Y6-Q6[:,:,4])/np.where(sd6>0,sd6,1)[:,None]
sstar = (R@pi)/(pi@pi)
m6 = W6.m.values; valid = sd6>0
trn = valid&(m6<500); val = valid&(m6>=500)&(m6<750)&W6.origin.isin([6,7]).values
lo,hi = np.percentile(sstar[trn],[5,95]); print('s* p5,p95', lo.round(2), hi.round(2), ' mean', sstar[trn].mean().round(2), 'n trn', trn.sum(), 'n val', val.sum())
sstar_c = np.clip(sstar, lo, hi)
# oracle: ridge on standardized cols30, target clipped s*
Fm = FEd[cols30].values; mu_f, sd_f = Fm[trn].mean(0), Fm[trn].std(0)+1e-12; Fz = (Fm-mu_f)/sd_f
def ridge(Xm, yv, lam): 
    A = Xm.T@Xm + lam*np.eye(Xm.shape[1]); return np.linalg.solve(A, Xm.T@yv)
Fz1 = np.c_[Fz, np.ones(len(Fz))]
w_or = ridge(Fz1[trn], sstar_c[trn], 30.0)
T_or = Fz1@w_or
print('oracle R2 trn', 1-np.var(sstar_c[trn]-T_or[trn])/np.var(sstar_c[trn]), ' val', 1-np.var(sstar_c[val]-T_or[val])/np.var(sstar_c[val]))
# sim helpers on W6 windows
def sim_eval(idx, shift6, lam=1.0, prof=pi):
    qq = Q6[idx] + (sd6[idx]*lam)[:,None,None]*(prof[None,:,None]*shift6[idx][:,None,None])
    return qq
def eval_sim(idx, qq):
    yy = Y6[idx]; aa = np.abs(yy).sum(1); scl = madraw6[idx]
    q0 = Q6[idx]; l0 = ql(q0,yy); l1 = ql(qq,yy)
    m0 = mase_w(q0,yy,scl); m1 = mase_w(qq,yy,scl)
    return round(100*(l1.sum()/l0.sum()-1),2), round(100*(m1.mean()/m0.mean()-1),2), round(l0.sum()/aa.sum(),5)
vi = np.where(val)[0]
S_v4b = 0.83*T_old     # realized 6-step shift of v4b (sigma units)
print('VAL n=',len(vi),' v4b decode sim (crps%, mase%, orig crps):', eval_sim(vi, sim_eval(vi, S_v4b)))
for lam in (0.8,1.0,1.2): print(' oracle lam',lam, eval_sim(vi, sim_eval(vi, T_or, lam)))
```