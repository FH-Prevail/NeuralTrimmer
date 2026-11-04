Kept the frozen repair in `/work/edited`: **44,800 weight values across 35 MLP neurons** in `stacked_xf.17.ff1.weight`, `stacked_xf.18.ff1.weight`, and `stacked_xf.19.ff1.weight`.

The diagnosed failure was excessive suppression of emerging and noisy trends in the final three transformer layers. I changed selected neurons’ outgoing components along the recovered trend direction. On a controlled emerging-growth example, the forecast slope changed from **−0.412 to +0.125**; established trends and flat-noise controls changed much less.

The causal tests supported this mechanism: increasing correction strength produced progressively larger gains. Equal-sized edits in an orthogonal direction worsened both metrics, and reversing the repair worsened CRPS **13.26%** and MASE **15.59%** on exploration series.

The candidate was frozen before testing **9,379 reserved series**. Both metrics improved at every confirmation origin:

| Years withheld at origin | Eligible series | CRPS change | MASE change |
|---:|---:|---:|---:|
| 6 | 9,379 | −6.31% | −7.85% |
| 12 | 7,797 | −5.12% | −6.42% |
| 18 | 5,824 | −4.01% | −5.19% |
| 24 | 3,778 | −2.94% | −5.18% |
| 30 | 3,103 | −2.87% | −6.50% |
| 36 | 1,451 | −1.57% | −3.42% |

At origin 6, CRPS fell **0.137471 → 0.128801** and MASE **3.887447 → 3.582225**, with gains exceeding 21 and 29 paired standard errors respectively. All six categories improved there. Across all confirmation windows, gains were **4.88% CRPS** and **6.35% MASE**, remaining clear with uncertainty clustered by series.

Abrupt steps and final dips can still trigger excessive extrapolation; the small subgroup with histories over 80 observations showed uncertain regressions. These limitations remain documented.

The held-out improvements and directional controls support expecting better annual forecasting beyond the exploration set. Final hashes match the pre-confirmation freeze. Details are in [notes](/work/notes.md) and the [frozen manifest](/work/frozen_manifest.json).