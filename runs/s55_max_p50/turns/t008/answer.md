The baselines show the data is strongly trending: naive MASE is 4.70, while drift extrapolation from the full history gives 3.43 and from the last 10 values gives 3.21. The mean future slope is about 1.06 mean-abs-change units per year, and future slope has a coefficient of about 0.75 on past slope (correlation 0.46). A model that damps or ignores trends would therefore lose a lot.

For the first forward pass I'll run a diagnostic forecast with the original model on a random half of the practice items. I'll use the tool's own sampling, so I don't have to paste long id lists, and origins 6 and 7 for about 18,000 windows. I'll read the sampled ids from the saved file afterwards and treat that sample as the exploration set, with the remaining items kept for confirmation. The summaries should show bias, interval coverage and width, and slope behaviour, which tell me what to chase.

```forward
{"type": "forecast", "model": "original", "items": {"sample": 9000, "seed": 7}, "origins": [6, 7]}
```