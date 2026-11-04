The learning curve is gently rising. Doubling the EXPL data adds about 0.3 pt for the label-informed target (−15.4% at 7k windows to −16.0% at 17k, still climbing slowly). More data is worth having, but it is a small effect compared with the label-informed target itself.

Next, the real test of that idea. I build v4b from the full-EXPL decoder with α = 0.5, ν = 0.1, and multiplier 0.95. The conversion constant is updated to the realized-shift slope I measured on v4a (0.819 × 1.043 ≈ 0.854). I check the decoded shift's spread against v4a's, then install v4b and run the same paired forward test as before (the same 18,000 windows), so v4b can be compared with v4a and v3b-1 window by window on the CONF items.

```python
import numpy as np, torch, os
beta_mix=np.asarray(r[2][0.1][:,1]); np.save('/work/beta_mix_a05_nu01.npy',beta_mix)
s_mix=np.zeros(len(W)); b32=beta_mix.astype(np.float32)
for a in range(0,len(W),2000):
    blk=(np.asarray(Xm[a:a+2000])-mu_col)@b32; s_mix[a:a+2000]=(blk[:,0]-blk[:,1])/2
print('std of decoded s on CONF: v4b(mix) %.3f  v4a(E2) %.3f ; corr %.3f'%(s_mix[conf].std(),s_new[conf].std(),np.corrcoef(s_mix[conf],s_new[conf])[0,1]))
mult=0.95; conv=0.854
rho_b=mult*beta_mix[:1280]/conv; beta_b=mult*beta_mix[1280:]/conv
ff0_b,ff1_b=build_edit(rho_b,beta_b)
os.makedirs('/work/cand_v4b',exist_ok=True)
np.save('/work/cand_v4b/stacked_xf.19.ff0.weight.npy',ff0_b.astype(np.float32)); np.save('/work/cand_v4b/stacked_xf.19.ff1.weight.npy',ff1_b.astype(np.float32))
np.savez('/work/ingredients_v4b.npz',rho_x=rho_b,beta_full=beta_b,mult=mult,conv=conv,alpha=0.5,nu=0.1)
for nm,arr in (('stacked_xf.19.ff0.weight',ff0_b),('stacked_xf.19.ff1.weight',ff1_b)): save_edit(nm,torch.tensor(arr.astype(np.float32)))
print(edited())
open('/work/notes.md','a').write("""
- fwd_25: v4a (E2-oracle distilled, mult .95/.819) vs original on fwd_11 windows: all 18000: CRPS .11446 (-17.36%), MASE -18.7% (v3b-1: -16.99/-17.9). Honest CONF L>=13 (n=7082): v4a CRPS -15.98% MASE -18.4% vs v3b-1 -15.67/-17.6; origin-0-length-mix: -15.95/-18.1 vs -15.38/-16.8; paired CONF v4a-v3b-1 -0.49% (2 se). Realized 6-step shift vs designed: slope 1.043, corr .95 -> conversion const .819*1.043=.854. Dose-response of v4a on CONF: optimum multiplier ~0.9 (crps0 -16.3 vs -15.95 at 1.0); matches sim optimum.
- Ceilings (exact features, sim CONF crps0): E2 gated-linear oracle -15.9; GBM(depth5) -16.6; 2-profile oracle -16.7 (not pursued). => median shift ~saturated; decode noise costs .7-1.3pt.
- LABEL-INFORMED DISTILLATION: ridge-decode target mix (1-a)*T_E2oracle + a*clip(s*,p5,p95): sim CONF crps0/mase0 (m=.9,nu=.03-.1): a=0 -14.84/-16.7 ; a=.4 -16.05/-17.9 ; a=.6 -16.05/-17.9 ; a=1 -15.5/-17.5. learning curve (a=.5): 7k windows -15.4, 17k -16.0.
- v4b built: beta_mix (a=.5, nu=.1, full EXPL 17.3k windows) * .95/.854 -> /work/cand_v4b ; installed as /work/edited for fwd_26 test. best so far real: v4a (/work/cand_v4a) ; backup v3b-1 = /work/best_3.
""")
```