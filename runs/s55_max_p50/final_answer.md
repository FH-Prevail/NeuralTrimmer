I changed two tensors in the last transformer layer's MLP, and nothing else:

- **`stacked_xf.19.ff0.weight`:** only rows 316 and 984 differ from the original. These are two near-dead neurons (importance ~300× below median) that I repurposed. They now read a trend-persistence feature from the MLP input, with row 984 holding +ρ and row 316 holding −ρ.
- **`stacked_xf.19.ff1.weight`:** the output columns of the same two neurons are set to ±ω. A rank-1 term is added to the other columns, so the layer also reads its own hidden activations. This gives a feedback law in which the shift is larger the less the model already extrapolates.

The tokenizer, both heads and all other tensors are untouched, and no tensor is a constant multiple of an original. Because silu(z) − silu(−z) = z, the neuron pair is an exactly linear path. The layer's RMSNorm also leaves the sign-flip averaging intact, so the shift is an odd function of the input, as flip invariance requires.

## What goes wrong in the original
- **Damped trend forecasts:** the forecast slope relative to the recent slope is about 0.25, against about 1.0 in the actual data. The median sits below the actual value in about 71% of windows, and the 10–90% interval covers only about 0.53.
- **Selective, not inherent:** clean ramps are extrapolated almost perfectly (slope ratio 0.92–1.06), but irregular, random-walk-like trends are treated as noise. For these, the model's response to the last year-on-year change is negative (−0.18, against +0.5 to +0.7 in the data), so it reverses the move.
- **Where the gate sits:** the trend slope is linearly decodable from the residual stream at every layer. An attribution along the forecast-change readout shows MLPs 0–3 and 18–19 add the signal for clean trends and shut it off or flip it for irregular ones.
- **MLP19 in detail:** about 10 of its 1,280 neurons carry 85% of the clean-versus-irregular gap: 1236, 696, 706, 192, 343, 1194, 861, 521, 1104 and 226.

## Causal evidence
- **Knock-out of the gate neurons**, zeroing their output columns on original weights, over 18,000 windows:

| Ablation | Clean-trend slope change (obs / pred) | Irregular slope change (obs / pred) | CRPS change |
|---|---|---|---|
| 10 gate neurons | −0.52 / −0.47 | −0.16 / −0.14 | +13.0% |
| 30 gate neurons | −0.77 / −0.68 | −0.21 / −0.17 | +18.8% |
| 10 ungated control neurons | −0.12 / −0.11 | −0.11 / −0.11 | +4.2% |

  The effect is dose-dependent and specific. The control shifts both regimes equally, as predicted.
- **Strength of the edit itself** (clean-hold set, origins 6–7, strengths 0.5 / 0.7 / 0.85 / 1.2): CRPS −17.6 / −18.4 / −17.6 / −13.6%. I kept 0.7.
- **Sign reversal:** CRPS +51.6% and forecast slope ratio −0.46.
- **Ablating the edit's two readouts:** with only the input readout, CRPS improves by 15.5%. With only the hidden-state readout, CRPS gets worse by 4.2%, so the two parts work together.

## Measured gains (lower is better)

Held-out series are those with md5(item_id) ≥ 750, never used in any fit. Context length is 13 or more. Results are paired against the unedited model.

| Windows | CRPS change | MASE change |
|---|---|---|
| Origin 6, all 18,379 items | −19.3% (se ≈0.5%) | −21.6% |
| Origin 6, held-out items only | −18.6% (95% CI −20.5 to −16.8) | −20.9% (95% CI −22.1 to −19.6) |
| Origin 7, held-out items only | −17.6% | −18.6% |
| Origins 8–11, held-out items | −12.7% | −17.1% |
| Origins 9 / 12 / 15, all items | −13.2 / −12.8 / −14.0% | −15.6 / −16.9 / −17.1% |

- **Evaluation-like windows:** origin 6 is the closest proxy I have for the real evaluation windows, and it also gives the largest gains.
- **Weighting to the real length mix:** weighting the held-out set to the real origin-0 length mix gives about −16% CRPS and −18% MASE.
- **Consistency:** every M4 category and every context-length bin improves in the all-items passes. The held-out late-origin pass is the only exception: Demographic was +8.7% there on 252 windows, but with all items at origins 9–15 Demographic improved.
- **Integrity checks:** the final weights were re-run after the ablation experiments and reproduce the earlier results exactly. Forecasts are unchanged by batch composition up to float rounding.

## Known limits
- **Under-dispersed fans:** the fans are still too narrow (10–90% coverage 0.62 against 0.8). I deliberately did not widen them, because that would be a global knob.
- **Up-drift asymmetry:** M4's tendency for up-trends to persist more than down-trends cannot be represented under flip invariance.
- **Clean ramps:** these are overshot by roughly 30%.
- **Outliers:** a 10× outlier mid-series produces a spurious drift.
- **Long contexts:** series over 80 values gain little, about −2% to −9%.
- **Smooth, tight-fan series:** a few, such as demographic ones, are slightly worse.

The edited tensors are in `/work/edited`, with a backup in `/work/best_5`.