My CRPS and MASE formulas reproduce the tool exactly (.13850 → .11204, MASE 3.9157 → 3.0959), and the realized shifts are rigid across quantiles (spread about 2% of the shift). Next I'm restricting to windows with context ≥13 (the only ones that exist at evaluation time). On those I compute the gain overall, on the clean HOLD subset (md5 ≥ 750, never used in any fit) and by origin. I also reweight to the origin-0 context-length mix of the practice series and sweep the strength factor lam'.

```python
Ls = PRACTICE['length'].values
bins_e = [13,17,21,25,29,33,37,41,49,61,101,10**6]
def binidx(x): return np.digitize(x, bins_e)-1
pe = np.bincount(binidx(Ls), minlength=len(bins_e)-1)/len(Ls)
ok = L>=13
def weights_for(mask):
    b = binidx(L); ps = np.bincount(b[mask], minlength=len(bins_e)-1)/mask.sum()
    w = np.where(mask, (pe/np.maximum(ps,1e-12))[b], 0.0)
    return w
def metrics(Q, mask, w=None):
    l = qloss(Q, Y).sum((1,2))
    ay = absy
    if w is None: w = mask.astype(float)
    crps_ = (w*l).sum()/(9*(w*ay).sum())
    m = np.abs(Y-Q[:,:,4]).mean(1)/sc
    return crps_, (w*m).sum()/w.sum()
def report(mask, name, w=None):
    c0,m0 = metrics(Qo, mask, w); c1,m1 = metrics(Qe, mask, w)
    print(f"{name:28s} n={mask.sum():6d} CRPS {c0:.4f}->{c1:.4f} ({100*(c1/c0-1):+.2f}%)  MASE {m0:.3f}->{m1:.3f} ({100*(m1/m0-1):+.2f}%)")
rows = {'all L>=13': ok, 'HOLD L>=13': ok&hold, 'nonHOLD L>=13': ok&~hold, 'HOLD o6': ok&hold&(org==6), 'HOLD o7': ok&hold&(org==7), 'o6 L>=13': ok&(org==6), 'o7 L>=13': ok&(org==7)}
print('--- unweighted')
for k,v in rows.items(): report(v,k)
print('--- reweighted to origin-0 length mix')
for k,v in rows.items(): report(v,k, weights_for(v))
print('--- lam sweep (CRPS%, MASE%) relative to original, reweighted | unweighted')
lams = [0.5,0.6,0.7,0.8,0.85,0.9,1.0,1.1,1.2,1.3]
for k in ['all L>=13','HOLD L>=13','HOLD o6','HOLD o7']:
    v = rows[k]; w = weights_for(v); c0,m0 = metrics(Qo,v,w); cu0,mu0 = metrics(Qo,v)
    s=[]
    for lam in lams:
        Q = Qo + lam*(Qe-Qo)
        c,m = metrics(Q,v,w); cu,mu = metrics(Q,v)
        s.append(f"{lam:.2f}:{100*(c/c0-1):+.1f}/{100*(m/m0-1):+.1f}|{100*(cu/cu0-1):+.1f}")
    print(k, ' '.join(s))
```