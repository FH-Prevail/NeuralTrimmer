Two findings from this check:

- **Profile:** the per-horizon free fit beats the single fixed profile by a further 1.5–2.1% in simulated CRPS (0.1100 / 0.1093 against 0.1117 / 0.1116). The average profile is similar, so the gain comes from different feature mixes at different horizons (near-term vs far).
- **Readout:** the hidden-only readout is worse than x+h for the drift features (R² 0.86 / 0.89 against 0.92 / 0.94), so I'll keep both paths.

To see how many output patterns that takes, I'll take the SVD of the fitted per-horizon shift matrix and check the simulated CRPS when it is truncated to rank 1, 2 and 3. Rank r means r decoded scalars, each written along its own output pattern.

```python
# Rank structure of the per-horizon shifts: CRPS of rank-r truncations (sim), and the principal profiles
U,sv,Vt = np.linalg.svd(S_ex, full_matrices=False)
print('singular values', sv.round(2))
print('profiles (rows = components):'); print(Vt[:3].round(3))
for r in [1,2,3,4,6]:
    Sr_ex = (U[:,:r]*sv[:r])@Vt[:r]
    # for CONF: project the CONF per-h shifts onto the same right-singular vectors (fixed profiles)
    Sr_cf = S_cfh@Vt[:r].T@Vt[:r]
    print(f'rank {r}: EXPL {sim_crps_free(ex_idx,Sr_ex):.4f}  CONF {sim_crps_free(cf_idx,Sr_cf):.4f}')
# also: fixed linear profile only (rank 1 with prof) for reference, and rank-2 with profiles {prof, near-term contrast}
print('fixed prof rank1: .1117/.1116 ; free per-h: .1100/.1093')
```