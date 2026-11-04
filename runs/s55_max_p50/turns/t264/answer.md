The oracle's 30 features are the 15 base features (`dall6, s5, s10, s32, curv6, d1, d2, d3, last5, lev, mnmx, O6, O3, O1, fu`) plus the products of `dall6`, `O6` and `s10` with `{vol, lnLc, mad, hL, dn}`. The regression failed because a constant context (sd = 0) produced NaNs, so I'll filter those out and recover `curv6`.

```python
# curv6 functional form (filter NaN windows).
rows=[]; tg=[]
for i in range(nT):
    s,o = W6.item_s.iloc[i], int(W6.origin.iloc[i]); h_=hist.loc[s]; c=h_[:len(h_)-o]
    if len(c)>=14 and c.std()>0:
        u=(c-c.mean())/c.std(); rows.append(u[-12:]); tg.append(F4['curv6'].values[i])
A = np.array(rows); tg=np.array(tg); Aa=np.c_[A,np.ones(len(A))]; ok=np.isfinite(tg)&np.isfinite(A).all(1)
coef = np.linalg.lstsq(Aa[ok], tg[ok], rcond=None)[0]
print('n',ok.sum(),'curv6 ~ linear in last 12 u: coef', np.round(coef[:12],3), 'icpt', round(coef[12],4), 'resid max', np.abs(Aa[ok]@coef-tg[ok]).max().round(4))
```