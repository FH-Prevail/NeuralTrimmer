The `idx_v4.pkl` contents were stored in the variable `ix` earlier, not `idx_v4`. I'll rerun the same block with the right name.

```python
# Print cols30 (from ix) and recover curv6 functional form from last 12 u values.
print('cols30:', ix['cols30'])
rows=[]; tg=[]
for i in range(nT):
    s,o = W6.item_s.iloc[i], int(W6.origin.iloc[i]); h_=hist.loc[s]; c=h_[:len(h_)-o]
    if len(c)>=14:
        u=(c-c.mean())/c.std(); rows.append(u[-12:]); tg.append(F4['curv6'].values[i])
A = np.array(rows); tg=np.array(tg); Aa=np.c_[A,np.ones(len(A))]
coef = np.linalg.lstsq(Aa, tg, rcond=None)[0]
print('curv6 ~ linear in last 12 u: coef', np.round(coef[:12],3), 'icpt', round(coef[12],4), 'resid max', np.abs(Aa@coef-tg).max().round(4))
```