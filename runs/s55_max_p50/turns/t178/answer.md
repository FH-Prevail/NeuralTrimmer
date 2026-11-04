Practice lengths: 31% are 13-20, 32% are 21-32, 27% are 33-48, 10% are 49-60, and only 1.4% exceed 60. Since origin-0 evaluation windows use the full history as context, the 33-60 range covers about 37% of the evaluation windows. My thin samples there (CONF only 250 windows over 48) show gains of -10% at ctx 33-48 and just -1.6% above 48.

I'll spend a pass on this. Both models, all series with at least 55 values, origins 6 through 13, giving thousands of windows with contexts of 42 to about 270. I'll analyze them by context bin afterwards to see whether v3b-1's long-context gain is real and whether any harm appears.

```forward
{"type": "forecast", "model": "both", "items": {"min_length": 55}, "origins": [6, 7, 8, 9, 10, 11, 12, 13]}
```