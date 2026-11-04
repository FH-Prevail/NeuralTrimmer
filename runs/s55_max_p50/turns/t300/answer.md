The probe shows the edit working as designed on irregular trends. On the six random walks with true drift +1 per step (expected 6-step change +6), the original forecasts +1.3 (length 25) and +2.1 (length 40) on average, while the edit forecasts +6.7 and +5.8. Edge cases are finite and scale-invariant: the huge, tiny and negative-scale ramps give identical results in units of the mean change, and the constant and zero series stay unchanged. 

Two cautions appear. Perfectly clean ramps are overshot by about 37% (8.2 versus the true 6.0 units of mean change), where the original was exact. And the length-150 random walk got a sign-reversed shift. To see whether either matters on real M4 windows, I'm looking at the smoothest and the most linear real windows and at the longest contexts, comparing original, edited and actual.

```python
# linearity of context in standardized units: R^2 of linear fit, and vol
def lin_r2(i):
    h = hist[ids[i]]; c = np.asarray(h[:len(h)-org[i]], float)
    t = np.arange(len(c)); p = np.polyfit(t, c, 1); r = c - np.polyval(p, t)
    return 1 - r.var()/max(c.var(),1e-12)
R2 = np.array([lin_r2(i) for i in range(len(ids))])
def seg_report(mask, name):
    c0=cr_bin(Qo,mask); c1=cr_bin(Qe,mask); m0=ms_bin(Qo,mask); m1=ms_bin(Qe,mask)
    sgn = np.sign(dall[mask]); 
    print(f"{name:34s} n={mask.sum():5d} CRPS {100*(c1/c0-1):+6.1f}%  MASE {100*(m1/m0-1):+6.1f}% | chg6 along drift (sigma): orig {np.median(chg_o[mask]*sgn):+.2f} edit {np.median(chg_e[mask]*sgn):+.2f} actual {np.median(chg_y[mask]*sgn):+.2f} | 6*dall {np.median(np.abs(6*dall[mask])):.2f}")
print('--- by linearity R2 of the context (real windows, L>=13)')
for lo_,hi_ in [(0.995,1.01),(0.98,0.995),(0.95,0.98),(0.9,0.95),(0.7,0.9),(-1,0.7)]:
    seg_report(ok&(R2>=lo_)&(R2<hi_), f"R2 in [{lo_},{hi_})")
print('--- very smooth (vol small)')
for lo_,hi_ in [(0,0.03),(0.03,0.06),(0.06,0.1)]:
    seg_report(ok&(vol>=lo_)&(vol<hi_), f"vol in [{lo_},{hi_})")
print('--- by category x smooth (vol<0.1)')
for c_ in np.unique(cat):
    seg_report(ok&(vol<0.1)&(cat==c_), f"{c_} vol<0.1")
print('--- longest contexts')
for lo_,hi_ in [(61,100),(101,150),(151,400)]:
    seg_report(ok&(L>=lo_)&(L<hi_), f"L in [{lo_},{hi_})")
```