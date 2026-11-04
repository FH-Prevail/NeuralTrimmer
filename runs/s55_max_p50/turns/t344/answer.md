Origin 9 over all items still gives CRPS −13.2% (se ≈0.5%) and MASE −15.6%, with every category better, including Demographic (−7.3%). That settles the earlier Demographic worry: the +8.7% at late origins was noise in a 252-window subset. Gains shrink with distance from the end of the series (−19.3%, −18.7%, then −13.2% at origins 6, 7 and 9), but the edit never turns harmful. Next is origin 12, to see how far this extends.

```forward
{"type": "forecast", "model": "both", "items": "all", "origins": [12]}
```