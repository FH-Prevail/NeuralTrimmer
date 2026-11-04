The ctx-length breakdown printed only one bin, which means the array `L` was overwritten by a scalar inside the feature loop. The "HOLD" numbers above therefore include windows with context shorter than 13, which the real evaluation never has and which the decoder was not trained on. I'll restore the context-length array from the pass file and redo the honest hold-out comparison with the proper L ≥ 13 filter and the evaluation length mix.

```python
# Redo HOLD comparison with correct context-length array (restore L), filter L>=13, bins, mix.
Lctx = O26['context_length'].astype(int)
bins_eval = [(13,20,.31),(21,32,.32),(33,48,.27),(49,60,.10),(61,10**6,.014)]
hold = md5a>=750
def rr(new, ref, mk, w=None):
    d = rel(new,ref,mk,w); return f"crps {d['crps_pct']:+.2f} (se {d['crps_diff_se_pct']:.2f}) mase {d['mase_pct']:+.2f} (se {d['mase_se_pct']:.2f}) n={d['n']}"
for nm,mk in (('HOLD L>=13',hold&(Lctx>=13)),('HOLD L<13',hold&(Lctx<13)),('HOLD all',hold)):
    print(nm); print('  v5 vs orig ', rr(E32,O32,mk)); print('  v4b vs orig', rr(E26,O26,mk)); print('  v5 vs v4b  ', rr(E32,E26,mk))
w_h = np.zeros(len(a))
for lo_,hi_,p in bins_eval:
    mb = (Lctx>=lo_)&(Lctx<=hi_)&hold
    if mb.sum(): w_h[mb] = p/mb.sum()
mwh = hold&(Lctx>=13)
print('HOLD L>=13 origin0-mix: v5 vs orig', rr(E32,O32,mwh,w_h)); print('                         v4b vs orig', rr(E26,O26,mwh,w_h)); print('                         v5 vs v4b ', rr(E32,E26,mwh,w_h))
for lo_,hi_ in ((13,20),(21,32),(33,48),(49,80),(81,400)):
    mb = hold&(Lctx>=lo_)&(Lctx<=hi_)
    if mb.sum()>30: print(f' HOLD ctx {lo_}-{hi_}: v5 vs orig', rr(E32,O32,mb), '| v4b vs orig', rr(E26,O26,mb), '| v5 vs v4b', rr(E32,E26,mb))
for o_ in (6,7):
    mb = hold&(origin==o_)&(Lctx>=13); print(f' HOLD L>=13 origin {o_}: v5 vs orig', rr(E32,O32,mb), '| v4b vs orig', rr(E26,O26,mb))
# in-sample comparisons for reference with L>=13
for nm,mk in (('md5 500-749 L>=13',(md5a>=500)&(md5a<750)&(Lctx>=13)),('md5<500 L>=13',(md5a<500)&(Lctx>=13))):
    print(nm,' v5 vs orig', rr(E32,O32,mk), '| v4b vs orig', rr(E26,O26,mk), '| v5 vs v4b', rr(E32,E26,mk))
```