# NeuralTrimmer explainer video (Remotion)

A 2-minute animation (1920x1080, 30 fps) explaining where the idea came from, the experiment, the results and the
conclusion. Output: `out/neuraltrimmer.mp4`.

Every number on screen comes from `src/data.json`, written from the paper's data by a script, so the video always
matches the paper.

## Scenes

1. Title
2. Where the idea came from (the "Sparks of Weight-Space Programming" blog post, Sina Mirshahi's question)
3. The model and the data (TimesFM 2.5, M4 Yearly, why this pair)
4. A fair test (sealed last 6 years, unseen series, practice data)
5. What goes wrong (trend damping, shown on a real test series)
6. The experiment (agent, sandbox, forward tool, rules; the four methods)
7. What the agents found (last layers, Sonnet's bold edit, Astra's careful edit, shared neurons)
8. Results on the sealed test
9. Side effects on 11 other datasets
10. Conclusion
11. Credits

## Commands

From the project root, after the paper data is up to date:

```
uv run python animation/scripts/export_data.py    # paper/data -> animation/src/data.json
cd animation
npm install
npm run studio                                    # preview and edit in the browser
npm run render                                    # -> out/neuraltrimmer.mp4
```

Scene lengths are set in `src/Video.tsx`; texts and layouts in `src/scenes.tsx`; colours (the same per method as in the
paper's figures) in `src/theme.ts`.

Remotion is free for individuals, small companies and non-profit organisations; check its licence before commercial
use by a larger company.
