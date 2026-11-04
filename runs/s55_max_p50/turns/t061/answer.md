The layer-19 reconstruction check passes (max error 1e-4), so I understand its mechanics, including the post-norm division by rms(y). The trend-writing neurons are partly concentrated: about 20 of them carry most of the clean-versus-noisy gap. But they are nonlinear gated units, so strengthening their input would amplify the same regularity gating. A cleaner repair is an ungated linear path, a neuron pair with ±ρ read weights and ±ω write weights, whose output is exactly linear because silu(z) − silu(−z) = z. It would read the slope feature and write the direction the point head converts into forecast slope. First, offline: if I inject slope via the OLS slope (what a linear read of the patch gives) rather than the whole-context average slope, what gain would that give? This sets the target strength.

```python
import numpy as np
osl_raw = osl*W.sd.values            # OLS slope of last <=32 values, raw units per step
okmask = okw
def posthoc(slope, cs_, mask):
    out=[]
    for cc in cs_:
        Qc = Q + cc*H[:,:,None]*slope[:,None,None]
        out.append((cc,)+tuple(np.round(score(Y,Qc,scale,mask),4)))
    return out
cgrid=(0.25,0.5,0.75,1.0,1.25)
print('OLS slope (raw)   EXPL:', posthoc(osl_raw, cgrid, E))
print('dall              EXPL:', posthoc(W.dall.values, cgrid, E))
# by length group for the OLS version at c=0.75 and 1.0 (EXPL), to see where gains are
for a,b in [(0,13),(14,20),(21,32),(33,64),(65,300)]:
    mk = E & (W.L.values>=a)&(W.L.values<=b)
    base = score(Y,Q,scale,mk)
    r75 = score(Y,Q+0.75*H[:,:,None]*osl_raw[:,None,None],scale,mk)
    r100= score(Y,Q+1.0*H[:,:,None]*osl_raw[:,None,None],scale,mk)
    print((a,b), mk.sum(), 'base', np.round(base,4), 'c=.75', np.round(r75,4), 'c=1', np.round(r100,4))
```