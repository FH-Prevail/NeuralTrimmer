Origin 6 across all 18,379 practice windows: CRPS 0.1393 → 0.1124 (−19.3%, se ≈0.5% relative), MASE 3.935 → 3.085 (−21.6%, se ≈0.3%). Every category improves: Demographic −12.2%, Industry −14.0%, Macro −17.0%, Other −18.5%, Finance −20.7%, Micro −24.1%. The share of windows with median below actual drops from 0.73 to 0.56, and the forecast slope relative to recent slope goes from 0.26 to 0.84, against 1.04 actual.

This run does three things:

1. Splits the result into the clean-hold subset (md5 ≥ 750) and the rest.
2. Checks whether scaling the realized shift offline (c·(edit − original)) matches the real lam runs I already have, so the emulation can be trusted.
3. Appends these findings to `/work/notes.md`.

```python
# Hypothesis: (1) HOLD-only origin-6 gain (clean) ~ -19%; (2) emulating lam by scaling the realized shift c*(edit-orig) reproduces real lam runs (validity check); (3) c* at origin 6 on HOLD tells whether lam .7 is well chosen for the test-like windows.
import numpy as np, hashlib
def ld(k, m):
    z = np.load(f'/work/fwd_{k}/forecast_{m}.npz'); return {kk: z[kk] for kk in z.files}
taus = np.arange(1, 10) / 10
def lossq(Q, y):
    f = Q.astype(np.float64); yy = y[:, :, None]
    return (2 * np.abs((yy - f) * ((yy <= f).astype(float) - taus))).sum(axis=(1, 2)) / 9
md = lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 1000
# ---- (2) emulation validity on early windows
E0 = ld(32, 'original'); E7 = ld(39, 'edited')
real = {'.5': ld(36, 'edited'), '.7': E7, '.85': ld(32, 'edited'), '1.2': ld(37, 'edited')}
Lc = E0['context_length']; sel = Lc >= 13; y = E0['y']
l0 = lossq(E0['q'], y); ay = np.abs(y).sum(1)
print('validity (ALL L>=13, early windows): lam | real CRPS% | emulated-from-.7 CRPS% | real MASE% | emul MASE%')
med0 = E0['q'][:, :, 4].astype(float); med7 = E7['q'][:, :, 4].astype(float)
# per-window scale for mase from stored: scale = mean|y-med0| / mase0
sc = np.abs(y - med0).mean(1) / E0['mase']
for lam, r in real.items():
    c = float(lam) / 0.7
    Qe = E0['q'] + c * (E7['q'] - E0['q'])
    le = lossq(Qe, y)
    ms_e = (np.abs(y - Qe[:, :, 4].astype(float)).mean(1) / sc)
    lr = lossq(r['q'], y)
    f = lambda a, b, m: 100 * (a[m].sum() / b[m].sum() - 1)
    g = lambda a, b, m: 100 * (np.nanmean(a[m]) / np.nanmean(b[m]) - 1)
    ok = sel & (sc > 0)
    print(f'{lam:>4s} | {f(lr, l0, sel):7.2f} | {f(le, l0, sel):7.2f} | {g(r["mase"], E0["mase"], ok):7.2f} | {g(ms_e, E0["mase"], ok):7.2f}')
# ---- (1),(3) origin 6 all items
O = ld(41, 'original'); E = ld(41, 'edited')
ids = O['item_id']; L = O['context_length']; y = O['y']
m = np.array([md(i) for i in ids]); hold = m >= 750
ok = (L >= 13)
l0 = lossq(O['q'], y); l1 = lossq(E['q'], y)
sc = np.abs(y - O['q'][:, :, 4].astype(float)).mean(1) / O['mase']
def rel(a, b, mask):
    num = (a - b)[mask].sum(); den = b[mask].sum(); r = num / den
    se = np.sqrt((((a - b) - r * b)[mask] ** 2).sum()) / den
    return 100 * r, 100 * se
def relm(a, b, mask):
    d = (a - b)[mask]; r = d.sum() / b[mask].sum()
    se = np.sqrt((((a - b) - r * b)[mask] ** 2).sum()) / b[mask].sum()
    return 100 * r, 100 * se
for lab, mk in [('ALL L>=13', ok), ('HOLD L>=13', ok & hold), ('nonHOLD L>=13', ok & ~hold)]:
    c1, s1 = rel(l1, l0, mk); m1, s2 = relm(E['mase'], O['mase'], mk & (sc > 0))
    print(f'origin 6 {lab:14s} n={int(mk.sum()):5d} CRPS {c1:6.2f}% (se {s1:.2f}) MASE {m1:6.2f}% (se {s2:.2f})')
# c* sweep on HOLD and ALL, origin 6
cs = np.round(np.arange(0.4, 1.61, 0.1), 2)
for lab, mk in [('HOLD', ok & hold), ('ALL', ok)]:
    row_c, row_m = [], []
    for c in cs:
        Qc = O['q'] + c * (E['q'] - O['q'])
        row_c.append(100 * (lossq(Qc, y)[mk].sum() / l0[mk].sum() - 1))
        mm = np.abs(y - Qc[:, :, 4].astype(float)).mean(1) / sc
        row_m.append(100 * (np.nanmean(mm[mk & (sc > 0)]) / np.nanmean(O['mase'][mk & (sc > 0)]) - 1))
    print(lab, 'c:', list(cs))
    print('  CRPS%', np.round(row_c, 2).tolist(), ' best c', cs[int(np.argmin(row_c))])
    print('  MASE%', np.round(row_m, 2).tolist(), ' best c', cs[int(np.argmin(row_m))])
# notes
with open('/work/notes.md', 'a') as fh:
    fh.write('\n\n## Progress (conversation 9)\n- state: /work/edited == best_5 (v5, lam .7) verified md5. Offline per-origin table (fwd_32/36/37/39 HOLD L>=13): origin 6: lam.5 -17.6/-19.2, lam.7 -18.5/-21.3, lam.85 -17.8/-21.2, lam1.2 -14.1/-18.1 (CRPS/MASE %); origin 7: .5 -17.7/-18.1, .7 -18.3/-19.1, .85 -17.4/-18.5, 1.2 -13.1/-14.9 => lam .7 kept.\n- fwd_40 (HOLD 1100 items x origins 8-11, both, lam .7): CRPS -12.7% (se 1.2), MASE -17.1% (se .8); by origin 8:-16.6 9:-13.7 10:-8.0 11:-12.1; better/worse windows 2745/1653. Demographic CRPS +8.7% (n=252; low-vol demog n=28 +37%), others -5.9..-17.8.\n- offline early vs late by category/vol: late origins want lower shift scale (c*~.8) than early (c*~1.0-1.1 at lam .7); Demographic c*~.4-.7; lam .7 = compromise.\n- fwd_41 (all 18379 items, origin 6, both): CRPS .13931->.11239 (-19.33%, se .5), MASE 3.935->3.085 (-21.6%); all categories improve (Demog -12.2, Finance -20.7, Industry -14.0, Macro -17.0, Micro -24.1, Other -18.5); ctx<=20 -17.8, 21-40 -23.5, 41-80 -9.4, >80 -2.0 (n=101); coverage .525->.622; fwd slope/recent .26->.84 (actual 1.04).\n')
print('notes appended')
```