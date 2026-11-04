The pure-drift fans (c=0 is a no-change forecast with the original spread) show the structure by length. Short series (≤32) want c≈1–2. The longer ones are different: at 41–60 the model's own median is better than pure drift (0.118 against 0.124), and the best result there is a blend (0.114 at a=0.5). v3a's realized CRPS is 1–6% above the ideal exact-feature blend in several bins, which is the cost of decode noise.

Next question: does the interval width also depend on series type? After the repair, coverage of the 10–90 interval is only 0.60. I'll compute the per-quantile calibration of v3a (fraction of actuals below each quantile) by horizon, and the CRPS-optimal fan-widening factor by length bin and volatility bin, to see whether the miscalibration is uniform or structured.

```python
# Calibration of v3a: empirical CDF at each quantile by horizon; optimal fan-scaling by length / volatility bins
def crps_scaled(q, y, s):
    med = q[:,:,4:5]
    return crps_w(med + s*(q-med), y)
den = np.abs(Y).sum()
print('PIT (frac y<=q_k) by horizon, v3a'); 
pit = (Y[:,:,None] <= qe).mean(axis=0)   # (6,9)
print(pd.DataFrame(pit, index=[f'h{i}' for i in range(1,7)], columns=[f'q{k}' for k in range(1,10)]).round(3).to_string())
ss = [1.0,1.2,1.4,1.6,1.8,2.0,2.4]
print('overall crps vs scale s:', [round(crps_scaled(qe,Y,s).sum()/den,4) for s in ss])
volb = pd.qcut(Fd.vol, 5, labels=False).values
rows=[]
for name,grp in [('L',[(13,16),(17,20),(21,26),(27,32),(33,40),(41,60),(61,300)])]:
    for lo,hi in grp:
        m=((Fd.L>=lo)&(Fd.L<=hi)).values; d=np.abs(Y[m]).sum()
        rows.append([f'L{lo}-{hi}', int(m.sum())]+[crps_scaled(qe[m],Y[m],s).sum()/d for s in ss])
for b in range(5):
    m=(volb==b); d=np.abs(Y[m]).sum()
    rows.append([f'vol{b}', int(m.sum())]+[crps_scaled(qe[m],Y[m],s).sum()/d for s in ss])
print(pd.DataFrame(rows, columns=['bin','n']+[f's={s}' for s in ss]).round(4).to_string())
```