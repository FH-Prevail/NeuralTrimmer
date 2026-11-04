The split rule reproduces the earlier honest numbers, so the confirmation items are untouched by v4b's decoder fit. On them v4b beats v4a by -1.03% CRPS (se 0.11) and -1.22% MASE (se 0.11), and against the original it gives -17.6% CRPS and -19.5% MASE. With the context-length mix of the true evaluation windows it is -16.6% CRPS and -19.1% MASE. v4b becomes the current best, and I'll back it up as /work/best_4.

Before investing more, I'll check two things offline on the fwd_26 per-window forecasts:
1. **Tail risk.** The edit is a linear function of activations, so a few unusual series could get very large shifts. I'll look at the distribution of the realized shift in scale units and at the worst windows.
2. **Strength.** I'll scale the realized shift by λ from 0.6 to 1.4 on CONF, by origin, to see whether strength 1.0 is still the optimum for v4b, especially at origins 6-7, which are closest to the real evaluation windows.

```python
# Backup v4b as best_4; tail-risk of realized shifts; dose-response (lambda scaling of the realized shift) on CONF by origin.
import shutil, glob
if os.path.exists('/work/best_4'): shutil.rmtree('/work/best_4')
shutil.copytree('/work/edited','/work/best_4')
print('edited:', sorted(os.listdir('/work/edited')), ' equal to cand_v4b:', all(
    open(f'/work/edited/{f}','rb').read()==open(f'/work/cand_v4b/{f}','rb').read() for f in os.listdir('/work/edited') if os.path.exists(f'/work/cand_v4b/{f}')))
PR = PRACTICE.set_index('item_id')
scale = np.zeros(len(ids))
for i,(s,k) in enumerate(zip(ids, origin)):
    h = PR.loc[s,'history']; ctx = h[:len(h)-k]
    scale[i] = np.mean(np.abs(np.diff(ctx)))
qo, qe = O26['q'].astype(np.float64), E26['q'].astype(np.float64); y = O26['y']
sh = (qe[:,:,4]-qo[:,:,4])/scale[:,None]          # median shift in scale units, per h
print('shift (scale units) percentiles at h=6:', np.percentile(sh[:,5],[0.1,1,5,25,50,75,95,99,99.9]).round(2))
print('abs shift max', np.abs(sh).max().round(2))
# window-level gain (relative to abs_y) and tails
d = (E26['ql_sum']-O26['ql_sum'])/a
print('per-window rel diff percentiles', np.percentile(d,[0.1,1,5,50,95,99,99.9]).round(3))
big = np.argsort(-(E26['ql_sum']-O26['ql_sum']))[:5]
print('worst windows: item,orig,L, ql diff/abs_y, shift6, mase_o, mase_e')
for i in big: print(ids[i], origin[i], L[i], round(d[i],2), round(sh[i,5],2), round(O26['mase'][i],2), round(E26['mase'][i],2))
# share of total gain from top 1% windows
gain = O26['ql_sum']-E26['ql_sum']
print('share of total gain from top1% windows', round(np.sort(gain)[::-1][:180].sum()/gain.sum(),3), ' loss share from worst 1%', round(np.sort(gain)[:180].sum()/gain.sum(),3))
# dose-response on CONF by origin
def ql(q, y):
    taus = np.arange(1,10)/10
    e = y[:,:,None]-q
    return (2*np.abs(e*((e<=0)-taus))).mean(axis=2).sum(axis=1)   # per-window sum over h, mean over q
def mase_w(q, y, sc): return (np.abs(y-q[:,:,4])/sc[:,None]).mean(axis=1)
base_ql = ql(qo,y); print('check ql vs file', np.abs(base_ql-O26['ql_sum']).max())
print('lam | CONF all: crps%, mase% | origin6 crps%, mase% | origin7 crps%, mase%')
for lam in (0.6,0.8,0.9,1.0,1.1,1.2,1.4):
    qq = qo + lam*(qe-qo); lq = ql(qq,y); mm = mase_w(qq,y,scale)
    out=[]
    for mk in (conf, conf&(origin==6), conf&(origin==7)):
        out += [round(100*(lq[mk].sum()/base_ql[mk].sum()-1),2), round(100*(mm[mk].mean()/mase_w(qo,y,scale)[mk].mean()-1),2)]
    print(lam, out)
```