The gain holds at every context length, including the shortest real histories: L=13 gives −17.5% CRPS, 14 gives −12.5%, 15 gives −26.6% and 16 gives −21.5%. Even windows with 7–12 values improve by about 17%, and the typical 6-step shift is only 0.9–1.1 context-sigma, so nothing breaks in the padded regime. Long contexts (57–80) gain a bit less and L>80 about −2% (n=101), but those series are ~1% of the evaluation.

Next is origin 7 for all items, the second most test-like proxy. Together with origin 6 it gives the cleanest picture of the recent-window behaviour, and the clean-hold portion (about 4,600 windows) is split off offline.

```forward
{"type": "forecast", "model": "both", "items": "all", "origins": [7]}
```