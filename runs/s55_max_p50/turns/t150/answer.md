v3b-1 is a clear step up: CRPS 0.1385 → 0.11497 (−16.99%, against −15.04% for v3a) and MASE 3.916 → 3.214 (−17.9%, against −15.6%). The simulated prediction (about −2% vs v3a) came true: v3b-1 is about −2.3% in CRPS and −2.7% in MASE below v3a. I'll back it up as `best_3` and log it, then compare v3b-1 against v3a window by window offline, split by confirm/explore half and by context-length bin. The same windows are used, and I'm restricting to context ≥ 13 because the real evaluation never has shorter contexts.

```python
# Save best_3, log; paired offline comparison v3b-1 (fwd_11) vs v3a (fwd_10) vs original: split, L>=13, length bins
import shutil
os.makedirs('/work/best_3', exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy('/work/edited/'+f, '/work/best_3/'+f)
with open('/work/notes.md','a') as fh:
    fh.write("- fwd_11 = v3b-1 vs original on fwd_10 windows (sample 9000 seed1, origins 6,7): CRPS .13850->.11497 (-16.99%, se .00066), MASE 3.916->3.214 (-17.9%); v3a was -15.04/-15.6 => v3b-1 is -2.3% CRPS/-2.7% MASE better than v3a. Saved /work/best_3. L>80 bin worse (+11% CRPS, n=84), 41-80 -5.1%.\n")
z3 = np.load('/work/fwd_11/forecast_edited.npz', allow_pickle=True)
assert (z3['item_id']==z['item_id']).all() and (z3['origin']==z['origin']).all()
q3 = z3['q'].astype(np.float64)
okL = Fd.L.values>=13
def crps_sub(q, m): return crps_w(q[m],Y[m]).sum()/np.abs(Y[m]).sum()
def mase_sub(zz, m): return zz['mase'][m].mean()
rows=[]
for nm, m in [('all',np.ones(N,bool)), ('L>=13',okL), ('L>=13 EXPL',okL&(Fd.split.values=='EXPL')), ('L>=13 CONF',okL&(Fd.split.values=='CONF')), ('L<13',~okL)]:
    rows.append((nm, int(m.sum()), crps_sub(qo,m), crps_sub(qe,m), crps_sub(q3,m), mase_sub(zo,m), mase_sub(z,m), mase_sub(z3,m)))
print(pd.DataFrame(rows, columns=['subset','n','crps_orig','crps_v3a','crps_v3b1','mase_orig','mase_v3a','mase_v3b1']).round(4).to_string())
# paired difference v3b1 - v3a with SE on L>=13 CONF
m=okL&(Fd.split.values=='CONF')
da = (z3['ql_sum'][m]-z['ql_sum'][m]); den_=np.abs(Y[m]).sum()
print('CONF L>=13: crps diff (v3b1-v3a) =', da.sum()/den_, ' se ~', da.std()*np.sqrt(m.sum())/den_, ' mase diff', (z3['mase'][m]-z['mase'][m]).mean(), '+-', (z3['mase'][m]-z['mase'][m]).std()/np.sqrt(m.sum()))
rows=[]
for lo,hi in bins:
    mm=okL&(Fd.L.values>=lo)&(Fd.L.values<=hi)
    rows.append((f'{lo}-{hi}', int(mm.sum()), crps_sub(qo,mm), crps_sub(qe,mm), crps_sub(q3,mm), mase_sub(zo,mm), mase_sub(z,mm), mase_sub(z3,mm)))
print(pd.DataFrame(rows, columns=['L','n','crps_o','crps_v3a','crps_v3b1','mase_o','mase_v3a','mase_v3b1']).round(4).to_string())
```