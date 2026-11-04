That was a small bug of mine: `pd.qcut` on a numpy array already returns an ndarray. I'll fix the helper and re-run the same gate comparison.

```python
def qcut(x,k): return np.asarray(pd.qcut(pd.Series(x),k,labels=False,duplicates='drop'))
tests={'const gain (one bin)':np.zeros(len(F),int),'vol q5':qcut(vol,5),'vol q10':qcut(vol,10),'dn q5':qcut(dnv,5),'L q5':qcut(Lv,5),
       'vol q5 x L(<=20,21-32,>32)':qcut(vol,5)*10+np.digitize(Lv,[20.5,32.5]),'vol q4 x dn q4':qcut(vol,4)*10+qcut(dnv,4)}
for name,lab in tests.items():
    for cols in [('dall',),('ols32',),('dall','ols32')]:
        sc,_=gate_eval(lab,cols)
        print('%-28s %-14s CONF CRPS %.4f (%.1f%% vs v2)'%(name,'+'.join(cols),sc,100*(sc/b0-1)))
```