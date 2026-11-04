The sign reversal gives a clean causal result: with the edit's sign flipped, the forecast slope over the recent slope falls from +0.24 (original) to −0.46, and CRPS gets 51.6% worse (MASE +48.7%). Together with the earlier points, the response is monotone through zero: slope ratio −0.46, 0.24, 0.68, 0.90, 1.03 for strengths −.85, 0, .5, .85, 1.2 (actual 0.99). Now I analyse this pass and install lam = .7 to locate the real optimum.

```python
eval_variant(38, 'v5 sign reversed (-0.85)')
A8, B8 = build_edit(rho_x, bfull, lam=0.7/0.85)
save_edit('stacked_xf.19.ff0.weight', to_t(A8)); save_edit('stacked_xf.19.ff1.weight', to_t(B8))
with open('/work/notes.md','a') as f:
    f.write("""- (conv 8) REAL-WEIGHT ABLATIONS/DOSE-RESPONSE on fwd_32 windows (18000; HOLD=clean): x-only (pair neurons, h-part removed, fwd_34): CRPS .11696 (-15.5% all; HOLD -14.6/-15.6 MASE); h-only (rank-1 hidden readout only, fwd_35): CRPS +4.2%/MASE +7.9% (HURTS alone, shift corr .41 with v5): the two readouts are a joint solution (h part cancels nuisance variance of x readout). lam .5 (fwd_36): HOLD CRPS -17.64/MASE -18.67 (len-mix -15.72/-16.80), realized shift slope .67 vs v5; lam .85 (fwd_32): HOLD -17.60/-19.93 (len-mix -15.45/-17.45); lam 1.2 (fwd_37): HOLD -13.62/-16.58 (len-mix -11.80/-14.39), slope 1.21; sign reversed -.85 (fwd_38): all-windows CRPS .2099 (+51.6%), MASE +48.7%, forecast slope/recent -.46 (orig .24, v5 .90, actual .99). Quadratic interpolation on HOLD len-mix: CRPS optimum lam~.65 (-16.0), MASE optimum ~.74 (-17.65) => consider lam ~.7-.75 (in-sample windows prefer higher).
""")
print('installed v5 at lam 0.7')
```