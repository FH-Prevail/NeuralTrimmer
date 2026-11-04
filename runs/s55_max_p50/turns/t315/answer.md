Real dose-response on the HOLD windows (length-mix CRPS/MASE): lam .5 gives −15.7/−16.8, lam .85 gives −15.5/−17.5, and lam 1.2 gives −11.8/−14.4. Interpolating, the optimum is about lam ≈ .65 for CRPS and ≈ .74 for MASE. That is below the installed .85, because HOLD items are out-of-sample and prefer more shrinkage than the fitting windows do. I'll test lam ≈ .7 with real weights after the causal sign-reversal pass.

```forward
{"type": "forecast", "model": "edited", "items": {"sample": 9000, "seed": 1}, "origins": [6, 7]}
```