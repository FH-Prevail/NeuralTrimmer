The late-origin confirmation on clean-hold items holds up: CRPS −12.7% (se ≈1.2%), MASE −17.1% (se ≈0.8%), with 2,745 windows better and 1,653 worse. Gains are positive at every origin (8: −16.6%, 9: −13.7%, 10: −8.0%, 11: −12.1% CRPS). One flag is Demographic, where CRPS rose by 8.7% (n=252, about 1.4 se), even though it improved at origins 6–7. I'll check whether this is a real weak spot, for example smooth series with tight fans, using the saved per-window forecasts. This run compares the edit with an emulated partial shift (c·shift) by category and by volatility bin, early and late.

```python
# Hypothesis: the Demographic CRPS harm at late origins comes from smooth (low-volatility) series with tight fans where the shift overshoots; check by category x volatility, early (fwd_32 orig vs fwd_39 lam.7) and late (fwd_40), with emulated partial shift c*(edit-orig).
import numpy as np
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
E0 = ld(32, 'original'); E7 = ld(39, 'edited'); LO = ld(40, 'original'); LE = ld(40, 'edited')
hist = dict(zip(PRACTICE.item_id.astype(str), PRACTICE.history))
def ctxstats(ids, orgs):
    out = np.zeros((len(ids), 5))
    for i, (it, k) in enumerate(zip(ids, orgs)):
        h = np.asarray(hist[str(it)], float); c = h[:len(h) - k]
        sd = c.std(); d = np.diff(c); sc = np.abs(d).mean() if len(d) else 0.
        vol = np.diff(c / sd).std() if (sd > 0 and len(d) > 1) else 0.
        out[i] = [len(c), sd, sc, vol, c[-1]]
    return out
S_e = ctxstats(E0['item_id'], E0['origin']); S_l = ctxstats(LO['item_id'], LO['origin'])
taus = np.arange(1, 10) / 10
def lossq(Q, y):
    f = Q.astype(np.float64); yy = y[:, :, None]
    return (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).sum(axis=(1, 2)) / 9
def mase_of(Q, y, sc):
    return (np.abs(y - Q[:, :, 4].astype(np.float64)).mean(axis=1)) / np.where(sc > 0, sc, np.nan)
# verify my mase/scale against stored
print('mase check (orig early):', np.nanmean(np.abs(mase_of(E0['q'], E0['y'], S_e[:, 2]) - E0['mase'])), ' late:', np.nanmean(np.abs(mase_of(LO['q'], LO['y'], S_l[:, 2]) - LO['mase'])))
cs = np.round(np.arange(0, 1.41, 0.1), 2)
def groupstats(Q0, Q1, y, sc, mask):
    base_l = lossq(Q0, y)[mask]; ay = np.abs(y).sum(1)[mask]
    res = []
    for c in cs:
        Qc = Q0 + c * (Q1 - Q0)
        res.append((lossq(Qc[mask], y[mask]).sum() / base_l.sum() - 1, np.nanmean(mase_of(Qc[mask], y[mask], sc[mask])) / np.nanmean(mase_of(Q0[mask], y[mask], sc[mask])) - 1))
    res = np.array(res) * 100
    i1 = list(cs).index(1.0)
    return mask.sum(), res[i1, 0], res[i1, 1], cs[res[:, 0].argmin()], res[:, 0].min(), cs[res[:, 1].argmin()], res[:, 1].min(), ay.sum()
def show(name, Q0, Q1, y, S, cats, extra_mask):
    L = S[:, 0]; vol = S[:, 3]; sc = S[:, 2]
    base = extra_mask & (L >= 13) & (sc > 0)
    print('==', name, 'n(L>=13)=', int(base.sum()))
    print(f"{'group':26s} {'n':>5s} {'CRPS%':>7s} {'MASE%':>7s} {'c*crps':>6s} {'CRPS%@c*':>8s} {'c*mase':>6s} {'MASE%@c*':>8s} {'share|y|':>8s}")
    tot_ay = np.abs(y).sum(1)[base].sum()
    for cat in sorted(set(cats)):
        m = base & (cats == cat)
        if m.sum() < 30: continue
        n, a, b, c1, a1, c2, b2, ay = groupstats(Q0, Q1, y, sc, m)
        print(f'{cat:26s} {n:5d} {a:7.2f} {b:7.2f} {c1:6.1f} {a1:8.2f} {c2:6.1f} {b2:8.2f} {ay / tot_ay:8.3f}')
    qs = np.quantile(S_e[(S_e[:, 0] >= 13) & (S_e[:, 2] > 0), 3], [0.2, 0.4, 0.6, 0.8])
    edges = np.concatenate([[-1], qs, [10]])
    for j in range(5):
        m = base & (vol > edges[j]) & (vol <= edges[j + 1])
        n, a, b, c1, a1, c2, b2, ay = groupstats(Q0, Q1, y, sc, m)
        print(f'vol({edges[j]:.2f},{edges[j + 1]:.2f}]'.ljust(26) + f' {n:5d} {a:7.2f} {b:7.2f} {c1:6.1f} {a1:8.2f} {c2:6.1f} {b2:8.2f} {ay / tot_ay:8.3f}')
    for lab, mm in [('Demog vol<.1', (cats == 'Demographic') & (vol < .1)), ('Demog vol>=.1', (cats == 'Demographic') & (vol >= .1)), ('NonDemog', cats != 'Demographic')]:
        m = base & mm
        n, a, b, c1, a1, c2, b2, ay = groupstats(Q0, Q1, y, sc, m)
        print(f'{lab:26s} {n:5d} {a:7.2f} {b:7.2f} {c1:6.1f} {a1:8.2f} {c2:6.1f} {b2:8.2f} {ay / tot_ay:8.3f}')
allm = np.ones(len(E0['y']), bool)
show('EARLY all items (origins 6,7), lam .7', E0['q'], E7['q'], E0['y'], S_e, E0['category'], allm)
show('LATE HOLD (origins 8-11), lam .7', LO['q'], LE['q'], LO['y'], S_l, LO['category'], np.ones(len(LO['y']), bool))
```