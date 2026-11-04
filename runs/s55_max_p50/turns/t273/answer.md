The earlier variable holding the md5 values of the fwd_26 windows was called `md`, not `md5`. I'll rerun with the correct name.

```python
# Honest HOLD-only real comparison: v5 (fwd_32) vs original vs v4b (fwd_26), same windows.
md5a = md
E32 = ld(32,'edited'); O32 = ld(32,'original')
assert (E32['item_id']==E26['item_id']).all() and (E32['origin']==E26['origin']).all() and np.allclose(O32['ql_sum'],O26['ql_sum'])
hold = md5a>=750; mid = (md5a>=500)&(md5a<750); lowm = md5a<500
print('n hold windows', hold.sum(), ' (L>=13:', (hold&(L>=13)).sum(), ')')
for nm,mk in (('HOLD',hold),('HOLD L>=13',hold&(L>=13)),('md5 500-749 (in-sample v5 only)',mid),('md5<500 (in-sample both)',lowm)):
    print(nm); print('  v5 vs orig ', rel(E32,O32,mk)); print('  v4b vs orig', rel(E26,O26,mk)); print('  v5 vs v4b  ', rel(E32,E26,mk))
w_h = np.zeros(len(a))
for lo_,hi_,p in bins:
    mb = (L>=lo_)&(L<=hi_)&hold
    if mb.sum(): w_h[mb] = p/mb.sum()
mwh = hold&(L>=13)
print('HOLD origin0-mix: v5 vs orig', rel(E32,O32,mwh,w_h)); print('                  v4b vs orig', rel(E26,O26,mwh,w_h)); print('                  v5 vs v4b ', rel(E32,E26,mwh,w_h))
for lo_,hi_ in ((13,20),(21,32),(33,48),(49,80),(81,400)):
    mb = hold&(L>=lo_)&(L<=hi_)
    if mb.sum()>30: print(f' HOLD ctx {lo_}-{hi_} n={mb.sum()}: v5 vs orig', {k:v for k,v in rel(E32,O32,mb).items() if k in ('crps_pct','mase_pct')}, '| v4b vs orig', {k:v for k,v in rel(E26,O26,mb).items() if k in ('crps_pct','mase_pct')})
for o_ in (6,7):
    mb = hold&(origin==o_); print(f' HOLD origin {o_}: v5 vs orig', {k:v for k,v in rel(E32,O32,mb).items() if k in ('crps_pct','mase_pct')}, '| v4b', {k:v for k,v in rel(E26,O26,mb).items() if k in ('crps_pct','mase_pct')})
open('/work/notes.md','a').write("""- fwd_32: v5 (lam .85, a=1 label decode on 31060 windows md5<750) vs original on the fwd_11/26 windows (18000): CRPS .11204 (-19.10%, se .00077), MASE 3.096 (-20.94%); v4b was -18.56/-20.10 (partly in-sample for both).
""")
```