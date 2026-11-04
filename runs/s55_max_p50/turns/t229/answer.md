The v3b-1 reconstruction matches the saved `best_3` tensors (ff0 to 9e-9, ff1 to 5e-5, float32 rounding of `f`), so the construction convention is confirmed. The new decode vector correlates 0.94 with the exact oracle shift on CONF and 0.91 with the old decode, with about 10% larger spread. I'll install v4a as the current edit (`best_3` stays as the backup) and run the paired forward test on exactly the windows fwd_11 used (sample 9000, seed 1, origins 6 and 7). The v3b-1 forecasts for those same windows are already saved, so I can compare the two edits directly on the CONF items, which were never used to fit v4a.

```python
import torch, numpy as np
for nm,arr in (('stacked_xf.19.ff0.weight',ff0_n),('stacked_xf.19.ff1.weight',ff1_n)):
    save_edit(nm, torch.tensor(arr.astype(np.float32)))
print(edited())
import shutil; shutil.copytree('/work/edited','/work/cand_v4a_installed',dirs_exist_ok=True)
open('/work/notes.md','a').write("""

## Progress (conversation 6)
- Rebuilt pipeline from scratch (v4): data = internals passes fwd_2,8,9,12,17,18 + new random/long-item passes fwd_19-24 (X_v5.npy, W_v5.pkl, QY_v5.npz; 30289 windows, L>=13; EXPL 17331, CONF 12958). Exact features (old24+new6; E1/E2 gated sets), closed-form ridge only (no Huber).
- Realized v3b-1 profile [.132,.291,.467,.663,.832,1.0]; fan translated rigidly (all quantiles shift equally); realized 6-step shift (sigma) ~ 0.819*s_old+0.057 (corr .93).
- sim (translate fan) on CONF: v3b-1 decode-sim crps0 -12.5 mase0 -13.7; exact-feature oracle E2 -15.8; distilled E2 decode (single ridge nu=.03 of oracle shift, mult .9-1.0) -15.2 / -16.8 => +2.6 pts over v3b-1 in sim. Decode R2 of oracle .88. Dropping O (own forecast) features loses 2.4 pts => feedback essential.
- v4a built: beta_E2 (/work/beta_E2_nu03.npy) * 0.95 / 0.819 -> rho_x,beta_full; same omega_u, f=.18939, pair 984/316 (build_edit verified vs best_3 to 5e-5). /work/cand_v4a. Installed as /work/edited for fwd_25 test (best_3 = v3b-1 backup).
""")
```