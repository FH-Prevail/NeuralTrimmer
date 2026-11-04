Most formulas reproduce F_v4 exactly:
- The slopes `s5`, `s10`, `s32` are 6 × the OLS slope of the last k values of u.
- `last5` is 6 × mean(Δu[-5:]).
- `mnmx` is 2(u[-1] − min)/(max − min) − 1.
- `O6`, `O3`, `O1` are the original median changes from the last value, in σ units.
- `fu` is the mean sign of the diffs (a near match).

Only `curv6` is unmatched. The best candidate has correlation 0.89, so I'll recover its functional form by regressing it on the last diffs and use that. Next I'll build all 30 exact features for the 40k windows, check them against F_v4, and fit a gated-linear oracle. The oracle regresses the label-optimal rigid shift on those features. The shift uses the realized horizon profile and is clipped at the 5th/95th percentiles. The fit uses the exploration items (md5 < 500). I'll evaluate it in the validated simulator on items with 500 ≤ md5 < 750, next to the v4b decode. The final hold-out (md5 ≥ 750) stays untouched.

```python
# Build exact features for all windows; label-optimal shift s*; oracle fit on md5<500; sim on VAL (500<=md5<750) vs v4b decode.
print('cols30:', idx_v4['cols30'] if not isinstance(idx_v4['cols30'], (int,np.integer)) else idx_v4['cols30'])
# curv6 functional form: regress F4.curv6 on last 12 u values
rows=[]; tg=[]
for i in range(nT):
    s,o = W6.item_s.iloc[i], int(W6.origin.iloc[i]); h_=hist.loc[s]; c=h_[:len(h_)-o]
    if len(c)>=14:
        u=(c-c.mean())/c.std(); rows.append(u[-12:]); tg.append(F4['curv6'].values[i])
A = np.array(rows); tg=np.array(tg); coef = np.linalg.lstsq(np.c_[A,np.ones(len(A))], tg, rcond=None)[0]
print('curv6 ~ linear in last 12 u: coef', np.round(coef[:12],3), 'icpt', round(coef[12],4), 'resid max', np.abs(np.c_[A,np.ones(len(A))]@coef-tg).max().round(4))
```