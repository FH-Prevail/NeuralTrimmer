Offline results from this analysis:

- **Early windows (origins 6–7):** Demographic improves (CRPS −10.4%, MASE −9.2%), and every other category and volatility bin improves too.
- **Late windows (origins 8–11):** Demographic worsens by 8.6% CRPS. About 56% of that comes from series with volatility below 0.1 and tight original fans: n=28, +37%, and the best shift scale there is about 0.1, which matches the weak spot I'd flagged before.
- **Overall effect:** Demographic is only ~4% of the |y| weight, so it costs about 0.2% of total CRPS at late origins. The best shift scale for the other categories is 0.8–1.1 at lam 0.7, so lam 0.7 sits between what early origins want (c≈1.0–1.1) and what late origins want (c≈0.8).

I'm not rebuilding the edit for that. Next I want the largest paired comparison at origin 6, the closest proxy to the real evaluation windows. This pass runs the original and the edited model on all 18,379 practice items at origin 6 (about 4,600 of them in the clean-hold set), and I'll split the clean-hold part offline.

```forward
{"type": "forecast", "model": "both", "items": "all", "origins": [6]}
```