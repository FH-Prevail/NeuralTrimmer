The component attribution suggests a few things, though the single ridge direction mixes contributions, so I won't treat it as causal:

- The late MLPs (layers 15–19) and the early MLPs (0–2) carry most of the forecast-slope variance.
- The attention outputs of layers 18 and 19 correlate negatively with the forecast slope, so they work against the trend readout.
- The embedding itself has a strongly negative slope-dependence along this direction.

Before choosing components to test by editing, I want to know how the damping depends on the input pattern. I can get this from the 18,000 forecasts I already have. For each window I'll fit a linear trend to the context and take its R² and the trend's slope in normalised units. Then I'll compare the model's forecast slope with the trend slope for clean, near-linear contexts versus noisy ones, split by context length. If even clean ramps are damped, the damping comes from the model's treatment of ramps. If only noisy series are damped, it's closer to a shrinkage prior.

```python
# Use all 18000 windows of pass 1 (F1 features) -> linear-trend fit quality vs model slope
def lin_feats(ids, orgs):
    out=[]
    for iid,k in zip(ids,orgs):
        h_=hist[iid]; c=h_[:len(h_)-int(k)]; n=len(c)
        t=np.arange(n); tm=t.mean(); cm=c.mean(); sd=c.std()
        if sd==0 or n<8: out.append((np.nan,)*3); continue
        b=((t-tm)*(c-cm)).sum()/((t-tm)**2).sum()
        fit=cm+b*(t-tm); r2_=1-((c-fit)**2).sum()/((c-cm)**2).sum()
        # noise: sd of first differences around mean diff relative to |mean diff|
        d=np.diff(c); 
        out.append((b/sd, r2_, d.std()/(abs(d.mean())+1e-9)))
    return np.array(out)
LF = lin_feats(z['item_id'].astype(str), z['origin'])
bn, r2lin, noise_ratio = LF.T
okk = m13 & ~np.isnan(bn) & (sd>0)
zl1 = (last-mu_c)/sd
T1 = (zfc[:,5]-zl1)/6; A1 = (zy[:,5]-zl1)/6
print('windows', okk.sum())
print('R2lin bin | n | median ramp slope (norm) | median model slope T | median actual A | T/ramp | A/ramp   (positive-slope windows only)')
for lo,hi in [(0.0,0.5),(0.5,0.8),(0.8,0.9),(0.9,0.95),(0.95,0.98),(0.98,0.995),(0.995,1.01)]:
    m = okk & (r2lin>=lo)&(r2lin<hi)&(bn>0)
    if m.sum()<20: continue
    print('%.3f-%.3f n=%5d ramp=%.3f T=%.3f A=%.3f  T/ramp=%.2f A/ramp=%.2f' % (lo,hi,m.sum(),np.median(bn[m]),np.median(T1[m]),np.median(A1[m]),np.median(T1[m]/bn[m]),np.median(A1[m]/bn[m])))
print('--- near-linear (R2>0.95, up) by context length')
for lo,hi in [(13,16),(17,20),(21,26),(27,32),(33,40),(41,64),(65,300)]:
    m = okk & (r2lin>0.95)&(bn>0)&(Lc>=lo)&(Lc<=hi)
    if m.sum()<15: continue
    print('N %3d-%3d n=%4d ramp=%.3f T=%.3f A=%.3f  T/ramp=%.2f A/ramp=%.2f' % (lo,hi,m.sum(),np.median(bn[m]),np.median(T1[m]),np.median(A1[m]),np.median(T1[m]/bn[m]),np.median(A1[m]/bn[m])))
```