Earlier probes were typed inline, so I'm keeping this one compact (about 45 series) but covering the cases that matter. Clean ramps, where the edit should do nothing. Irregular random-walk-with-drift series, where the edit should continue the trend and the original reverts it. Driftless and mean-reverting series, to see what the edit does without a persistent trend. And edge cases (constant, zeros, huge and tiny scales, negative values, length 13, a long series, a spike, a late jump) to check for NaNs or wild outputs. I'll generate them in the kernel, save them, and print the exact request JSON.

```python
rng = np.random.default_rng(8)
S, tags = [], []
def add(tag, v): tags.append(tag); S.append([float(x) for x in v])
t20 = np.arange(1,21); t30 = np.arange(1,31); t25=np.arange(1,26)
add('ramp_up_20', 100+2*t20); add('ramp_dn_20', 200-2*t20); add('ramp_up_30', 100+2*t30); add('exp5_25', 100*1.05**t25)
add('ramp_up_13', 100+2*np.arange(1,14)); add('ramp_up_60', 100+2*np.arange(1,61)); add('parab_25', 100+0.2*t25**2); add('ramp_dn_30', 300-3*t30)
# irregular trends: random walk with drift mu=1, sigma=1.5 (drift/noise .67)
for j in range(6): add(f'rwd25_{j}', 100+np.cumsum(rng.normal(1.0,1.5,25)))
for j in range(6): add(f'rwd40_{j}', 100+np.cumsum(rng.normal(1.0,1.5,40)))
# mean reverting AR(1) phi .5 around 100
for j in range(6):
    x=np.zeros(25); 
    for i in range(1,25): x[i]=0.5*x[i-1]+rng.normal(0,2)
    add(f'ar1_{j}', 100+x)
for j in range(6): add(f'rw0_{j}', 100+np.cumsum(rng.normal(0,1.5,25)))
add('const_20', np.full(20,100.0)); add('zeros_20', np.zeros(20)); add('huge_ramp', 1e9+1e7*t20); add('tiny_ramp', 1e-4*t20)
add('neg_ramp', -30+3*t20); add('len13_rwd', 100+np.cumsum(rng.normal(1.0,1.5,13)))
add('len150_rwd', 100+np.cumsum(rng.normal(1.0,1.5,150)))
sp = np.full(25,100.0)+rng.normal(0,0.5,25); sp[14]=1000.0; add('spike_25', sp)
lj = np.full(25,100.0)+rng.normal(0,0.5,25); lj[-1]+=15; add('lastjump_25', lj)
add('step_mid_30', np.r_[np.full(15,100.0), np.full(15,115.0)]+rng.normal(0,0.3,30))
fmt = lambda v: [float(f"{x:.4g}") if abs(x)<1e-2 or abs(x)>1e6 else round(x,2) for x in v]
Sfmt = [fmt(v) for v in S]
json.dump({'tags':tags,'series':Sfmt}, open('/work/probe8_series.json','w'))
req = {"type":"probe","model":"both","series":Sfmt,"horizon":6}
txt = json.dumps(req, separators=(',',':'))
print(len(tags), len(txt))
print(txt)
```