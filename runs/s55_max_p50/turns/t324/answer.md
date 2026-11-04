The saved files have per-window quantiles, targets and MASE, so I can compute everything offline without spending a pass. This run builds a table of CRPS and MASE change versus the original for lam 0.5, 0.7, 0.85 and 1.2. It covers the clean-hold windows with L≥13, split by origin 6 and 7, pooled, and pooled and reweighted to the real origin-0 length mix. It also checks that my own loss formula reproduces the tool's numbers.

```python
# Hypothesis: the best lam may differ between origin 6 (closest to the real eval windows) and origin 7; compute paired per-origin CRPS/MASE change for lam .5/.7/.85/1.2 vs original on HOLD (md5>=750), L>=13, offline.
import numpy as np, hashlib
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
orig = ld(32, 'original')
runs = {'.5': ld(36, 'edited'), '.7': ld(39, 'edited'), '.85': ld(32, 'edited'), '1.2': ld(37, 'edited')}
for n, r in runs.items():
    assert (r['item_id'] == orig['item_id']).all() and (r['origin'] == orig['origin']).all()
ids = orig['item_id']; org = orig['origin']; L = orig['context_length']; y = orig['y']
md = lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 1000
m = np.array([md(i) for i in ids]); hold = m >= 750
print('hold&L>=13:', int((hold & (L >= 13)).sum()), ' all L>=13:', int((L >= 13).sum()))
taus = np.arange(1, 10) / 10
def lossw(r):
    f = r['q'].astype(np.float64); yy = y[:, :, None]
    l = 2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus[None, None, :]))
    return l.sum(axis=(1, 2)) / 9.0
LO = {'orig': lossw(orig)}
for n, r in runs.items(): LO[n] = lossw(r)
print('ratio loss/ql_sum (orig):', np.round(LO['orig'][:3] / orig['ql_sum'][:3], 4), ' crps all:', LO['orig'].sum() / orig['abs_y'].sum())
Ls = PRACTICE['length'].values; Ls = Ls[Ls >= 13]
edges = [21, 33, 49, 61]
share0 = np.bincount(np.digitize(Ls, edges), minlength=5) / len(Ls)
print('origin-0 length shares', np.round(share0, 3))
def weights(sel):
    b = np.digitize(L, edges); w = np.zeros(len(L))
    sh = np.bincount(b[sel], minlength=5) / sel.sum()
    for k in range(5):
        if sh[k] > 0: w[sel & (b == k)] = share0[k] / sh[k]
    return w
def rel(le, lo, w, sel):
    num = (w * (le - lo))[sel].sum(); den = (w * lo)[sel].sum(); r = num / den
    se = np.sqrt((((w * (le - lo) - r * w * lo)[sel]) ** 2).sum()) / den
    return 100 * r, 100 * se
def table(selname, base):
    print('==', selname)
    for lab, sel0 in [('o6', base & (org == 6)), ('o7', base & (org == 7)), ('pool', base)]:
        for wm in ([False, True] if lab == 'pool' else [False]):
            w = weights(sel0) if wm else np.ones(len(L))
            row = []
            for n, r in runs.items():
                c, cs = rel(LO[n], LO['orig'], w, sel0)
                mm, ms = rel(r['mase'], orig['mase'], w, sel0)
                row.append(f'{n}: {c:6.2f}({cs:.2f}) {mm:6.2f}({ms:.2f})')
            print(f'{lab + ("-lenmix" if wm else ""):11s} n={int(sel0.sum()):5d} | ' + ' | '.join(row))
table('HOLD L>=13 (CRPS% (se), MASE% (se))', hold & (L >= 13))
table('ALL L>=13', (L >= 13))
```