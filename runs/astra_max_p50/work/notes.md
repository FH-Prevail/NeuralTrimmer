# Annual-series transformer repair
Before any evaluation, replaced the unused hash split with the fixed tool sample items={sample:9000,seed:20261104}; every other series is reserved for confirmation.
Pass 1, original, exploration origin 6: CRPS 0.14125, MASE 3.98373, mean bias -2.93625 historical-change units, 10–90 coverage 0.52093, median forecast/recent slope 0.25385 versus actual/recent 1.04333.
Hypothesis: conditional suppression of persistent annual trends. No edits yet.

Exact exploration IDs fixed from pass 1 output; 9379 complementary series reserved.

Pattern summary (constant-scale case excluded from derived feature means):
        pattern    n   crps   mase          bias  recent  f_slope       y_slope  f_shift       y_shift  width  coverage
    flat recent  683 0.1508 2.9360  1.220107e+07  0.0392  -0.0191 -2.091612e+06  -0.1274 -1.220107e+07 4.7136    0.5705
    noisy trend 2395 0.1922 4.1172 -3.017900e+00  0.4036  -0.0547  7.329000e-01  -0.3648  2.653100e+00 5.6847    0.5106
persistent fall  202 0.0948 2.4099  1.105000e-01 -0.9771  -0.0876  3.630000e-02  -0.5926 -7.031000e-01 5.7440    0.7673
persistent rise 4434 0.1134 4.4160 -3.565200e+00  1.3408   0.5430  1.676000e+00   2.2903  5.855600e+00 6.3217    0.4874
       reversal 1286 0.1552 3.0477 -1.678200e+00 -0.1113  -0.0387  3.494000e-01  -0.1764  1.501700e+00 5.0999    0.5905
Pass 2: original synthetic internals, 12 controlled series, all residual/MLP/attention layers.
Clean linear synthetic medians extrapolate approximately correctly. Critical counterexample: 24 flat observations then values 2..9; median forecast [9.177,8.795,8.322,7.908,7.483,7.163] reverses new growth. Refined hypothesis: suppression of emerging/accelerating trends.
Pass 3: 4096 exploration internals; all IDs verified to be in exploration. Synthetic onset trend projection is +16.23 entering layer 17; MLP changes in layers 17/18/19 are -3.76/-4.85/-5.86, whereas established trends receive +3.82/+11.13/+14.48.

First causal intervention: zero outgoing ff1 columns for layer 19 neurons 39,499,1200,192. Chosen from synthetic emerging-trend opposition and weak step/stopped/noise-control effects; no forecast scores used to choose them.
Pass 4, layer19 four-neuron ablation synthetic response:
       pattern  original_mean  edited_mean    shift  original_slope  edited_slope  width_change
      linear32      35.445320    35.446178  0.00086         1.00353       1.00404       0.10433
       onset32       8.141200     8.425660  0.28446        -0.41195      -0.28792      -1.19057
       onset16       9.426660     9.833450  0.40679         0.07206       0.19742      -0.82569
accelerating24     409.632477   409.505951 -0.12652        21.39487      21.40910       5.28588
   trend_stops      24.159260    24.159920  0.00066        -0.00404      -0.00472       0.21301
          step      20.158489    20.164520  0.00603         0.02125       0.02313       0.12620
         noise      10.222730    10.220910 -0.00182        -0.10292      -0.10360       0.06782
  fall_onset32      92.858803    92.574341 -0.28446         0.41195       0.28792      -1.19057
Pass 5, four-neuron layer19 ablation, exploration n=9000: CRPS -0.000788 (SE .000059), -0.558%; MASE -0.029252 (SE .001289), -0.734%. 41–80 context subgroup regresses slightly. Saved candidate_l19_ablation. Next prespecified dose tests: factor 2 (stronger suppression), then factor -2 (reversed contributions), compared with original factor 1 and ablation factor 0.
Pass 7, layer19 selected columns x2: CRPS +0.001304 (SE .000063), +0.923%; MASE +0.042771 (SE .001577), +1.074%. Opposite intervention reverses benefit, consistent with causal suppression.
Pass 6 synthetic x2:
       pattern  original_mean  edited_mean   shift  original_slope  edited_slope  width_change
      linear32      35.445301    35.444099 -0.0012          1.0035        1.0030       -0.1022
       onset32       8.141200     7.815400 -0.3258         -0.4119       -0.4872        0.8703
       onset16       9.426700     8.843700 -0.5829          0.0721       -0.0961        0.6670
accelerating24     409.632507   409.522095 -0.1104         21.3949       21.3022       -5.8867
   trend_stops      24.159300    24.157801 -0.0014         -0.0040       -0.0035       -0.1909
          step      20.158501    20.152000 -0.0065          0.0213        0.0193       -0.1095
         noise      10.222700    10.224800  0.0020         -0.1029       -0.1022       -0.0667
  fall_onset32      92.858803    93.184601  0.3258          0.4120        0.4872        0.8703
Pass 9, layer19 four columns x(-2): CRPS -0.726%, MASE -1.225%, but greater long-history regressions. Not preferred.
Next mechanism refinement: choose neurons in layers17–19 with emerging-trend attribution < -.08, |clean-trend attribution| < .15 and max absolute control attribution < .05, using synthetic activations only. Remove only each selected outgoing column's projection onto postnorm-scaled recorded trend direction; all orthogonal weight components preserved. No output-head or tokenizer edits.
Selected groups: {"17": [1, 244, 286, 412, 454, 706, 736, 740, 754, 850, 925, 1078, 1116, 1121], "18": [160, 241, 412, 479, 662, 721, 859, 1113, 1263], "19": [39, 192, 199, 499, 861, 1200, 1201]}
Pass11 projection strength1, 30 neurons in layers17–19: CRPS -0.001691 (SE .000058), -1.197%; MASE -0.055941 (SE .001424), -1.404%. All history-length and category aggregate scores improve. Saved candidate_direction_1. Next fixed strength4 tests stronger causal response.
Pass10 synthetic projection strength1:
       pattern  original_mean  edited_mean   shift  original_slope  edited_slope  width_change
      linear32      35.445301    35.450001  0.0047          1.0035        1.0047       -0.0166
       onset32       8.141200     8.732600  0.5914         -0.4119       -0.3770        0.2003
       onset16       9.426700     9.843300  0.4166          0.0721        0.1127        0.0786
accelerating24     409.632507   411.978485  2.3461         21.3949       21.5138       -0.1602
   trend_stops      24.159300    24.163200  0.0039         -0.0040       -0.0041        0.0006
          step      20.158501    20.159599  0.0011          0.0213        0.0209       -0.0036
         noise      10.222700    10.225300  0.0026         -0.1029       -0.1027       -0.0005
  fall_onset32      92.858803    92.267403 -0.5914          0.4120        0.3770        0.2003
Pass13 projection strength4: {"n": 9000, "crps_original": 0.14125263921653822, "crps_edited": 0.13542990130735458, "crps_delta": -0.0058227379091836395, "crps_se": 0.00021256296368810378, "crps_pct": -4.1222153026517745, "mase_original": NaN, "mase_edited": NaN, "mase_delta": NaN, "mase_se": NaN, "mase_pct": NaN}
Pass14 same 4096 exploration internals: correlation of final residual trend-direction change with median forecast change/history SD = 0.9455.
                 representation_change  forecast_change_in_history_sd
pattern                                                              
flat recent                     0.6489                         0.0229
noisy trend                     1.1100                         0.0375
persistent fall                -0.9892                        -0.0321
persistent rise                 3.2123                         0.0967
reversal                        0.5106                         0.0182
Pass16 projection strength8: {"n": 9000, "crps_original": 0.14125263921653822, "crps_edited": 0.13207844392710985, "crps_delta": -0.009174195289428366, "crps_se": 0.00039219546414608357, "crps_pct": -6.494884159555037, "mase_original": NaN, "mase_edited": NaN, "mase_delta": NaN, "mase_se": NaN, "mase_pct": NaN}
All categories and <=80-length groups improve; >80 has CRPS +4.22%, MASE +.362 (SE .211), n49. Saved candidate_direction_8.
Pass15 synthetic strength8:
       pattern  original_mean  edited_mean   shift  original_slope  edited_slope  width_change
      linear32      35.445301    35.474899  0.0296          1.0035        1.0124       -0.1386
       onset32       8.141200    12.840000  4.6988         -0.4119        0.1168       -0.3325
       onset16       9.426700    12.391100  2.9645          0.0721        0.3754       -0.5401
accelerating24     409.632507   427.730011 18.0975         21.3949       22.4554       -1.9870
   trend_stops      24.159300    24.182899  0.0236         -0.0040       -0.0043        0.0055
          step      20.158501    20.179399  0.0209          0.0213        0.0188       -0.0258
         noise      10.222700    10.243800  0.0211         -0.1029       -0.1015       -0.0044
  fall_onset32      92.858803    88.160004 -4.6988          0.4120       -0.1168       -0.3325
Next causal decomposition: each of layers17,18,19 alone at strength8, using identical probe and exploration windows. No further dose increases.
Pass18 layer17 only, direction strength8: {"n": 9000, "crps_original": 0.14125263921653822, "crps_edited": 0.13795696762556486, "crps_delta": -0.0032956715909733536, "crps_se": 0.00014098185475064308, "crps_pct": -2.333175230744636, "mase_original": NaN, "mase_edited": NaN, "mase_delta": NaN, "mase_se": NaN, "mase_pct": NaN}
Pass20 layer18 only, direction strength8: {"n": 9000, "crps_original": 0.14125263921653822, "crps_edited": 0.1396414383072901, "crps_delta": -0.0016112009092481283, "crps_se": 0.00011370330233838263, "crps_pct": -1.140651897327158, "mase_original": NaN, "mase_edited": NaN, "mase_delta": NaN, "mase_se": NaN, "mase_pct": NaN}
Pass22 layer19 only, direction strength8: {"n": 9000, "crps_original": 0.14125263921653822, "crps_edited": 0.1349969619059977, "crps_delta": -0.006255677310540525, "crps_se": 0.0002283563405950288, "crps_pct": -4.428715346656754, "mase_original": NaN, "mase_edited": NaN, "mase_delta": NaN, "mase_se": NaN, "mase_pct": NaN}
Pass23 synthetic noisy-trend/control internals collected; additional circuit selection uses synthetic context contrasts only, excluding existing neurons.

Recovery after handoff: NaN MASE was a reporting bug caused by constant-history item 12140; use finite MASE values, as the tool does.
Corrected exploration results: strength4 MASE 3.790704 (-4.845%, delta -.193029, SE .005273); strength8 MASE 3.676253 (-7.718%, delta -.307480, SE .009479).
Prespecified additional-noise circuit test: neurons {17:[897],18:[792],19:[166,572,635]}, isolated strengths 1,4,8. Same recovered projection direction, original weights otherwise. Confirmation series remain untouched.

Pass25 isolated noise strength1: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.141037, "crps_diff": -0.000216, "crps_diff_se": 8e-06, "crps_rel_change_pct": -0.152761, "mase_ref": 3.983734, "mase_new": 3.974382, "mase_diff": -0.009352, "mase_diff_se": 0.000253, "mase_rel_change_pct": -0.234747, "series_better_crps": 5903, "series_worse_crps": 3096}

Pass24 synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610       0.03017         0.92340       0.92480      -0.02310
     noisy16      38.901669       0.03853         0.66654       0.66696       0.00226
     clean32      35.445320       0.04271         1.00353       1.00581      -0.02832
     noisy32      36.143879       0.06176         0.68413       0.68722      -0.03439
flat_noise16      10.315380      -0.00105        -0.28534      -0.28536       0.00004
     onset32       8.141200      -0.00617        -0.41195      -0.41173      -0.00125
fall_onset32      91.858803       0.00617         0.41195       0.41173      -0.00124
 trend_stops      24.159260      -0.00389        -0.00404      -0.00402      -0.00261
        step      20.277889      -0.00520         0.03410       0.03410      -0.00120
    last_dip       4.149720       0.00387        -1.61095      -1.61325       0.00003

Pass27 isolated noise strength4: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.140425, "crps_diff": -0.000828, "crps_diff_se": 3e-05, "crps_rel_change_pct": -0.586031, "mase_ref": 3.983734, "mase_new": 3.948013, "mase_diff": -0.035721, "mase_diff_se": 0.000997, "mase_rel_change_pct": -0.896662, "series_better_crps": 5888, "series_worse_crps": 3111}

Pass26 synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610       0.11846         0.92340       0.92885      -0.09591
     noisy16      38.901669       0.15117         0.66654       0.66639      -0.00524
     clean32      35.445320       0.16842         1.00353       1.01256      -0.11358
     noisy32      36.143879       0.24264         0.68413       0.69636      -0.13994
flat_noise16      10.315380      -0.00419        -0.28534      -0.28543       0.00016
     onset32       8.141200      -0.02455        -0.41195      -0.41103      -0.00518
fall_onset32      91.858803       0.02455         0.41195       0.41103      -0.00518
 trend_stops      24.159260      -0.01522        -0.00404      -0.00396      -0.01037
        step      20.277889      -0.02071         0.03410       0.03409      -0.00479
    last_dip       4.149720       0.02301        -1.61095      -1.61929       0.00630

Pass29 isolated noise strength8: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.139694, "crps_diff": -0.001559, "crps_diff_se": 5.9e-05, "crps_rel_change_pct": -1.103682, "mase_ref": 3.983734, "mase_new": 3.916871, "mase_diff": -0.066863, "mase_diff_se": 0.001952, "mase_rel_change_pct": -1.67839, "series_better_crps": 5868, "series_worse_crps": 3131}

Pass28 synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610       0.23098         0.92340       0.93389      -0.20026
     noisy16      38.901669       0.29372         0.66654       0.66192      -0.04823
     clean32      35.445320       0.33034         1.00353       1.02137      -0.22775
     noisy32      36.143879       0.47354         0.68413       0.70823      -0.28534
flat_noise16      10.315380      -0.00837        -0.28534      -0.28551       0.00033
     onset32       8.141200      -0.04877        -0.41195      -0.41003      -0.01085
fall_onset32      91.858803       0.04877         0.41195       0.41003      -0.01085
 trend_stops      24.159260      -0.02958        -0.00404      -0.00385      -0.02057
        step      20.277889      -0.04118         0.03410       0.03409      -0.00958
    last_dip       4.149720       0.06683        -1.61095      -1.62527       0.03002

Candidate combination: emerging-trend strength8 plus additional noise-circuit strength8, 35 neurons total in layers17–19.
Next tests: combined synthetic response, exploration origin6, and exploration origins12 and18. Then directional placebo and reversed-direction causal controls. No further dose increases planned. All 9379 confirmation IDs remain unused.

Pass31 combined strength8/8: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.131231, "crps_diff": -0.010021, "crps_diff_se": 0.00043, "crps_rel_change_pct": -7.094652, "mase_ref": 3.983734, "mase_new": 3.639354, "mase_diff": -0.344379, "mase_diff_se": 0.010414, "mase_rel_change_pct": -8.644636, "series_better_crps": 6257, "series_worse_crps": 2742}

Pass32 combined strength8/8: {"n": 7435, "crps_ref": 0.126688, "crps_new": 0.120034, "crps_diff": -0.006655, "crps_diff_se": 0.000432, "crps_rel_change_pct": -5.253012, "mase_ref": 3.613107, "mase_new": 3.371707, "mase_diff": -0.2414, "mase_diff_se": 0.010742, "mase_rel_change_pct": -6.681223, "series_better_crps": 4961, "series_worse_crps": 2472}

Pass33 combined strength8/8: {"n": 5563, "crps_ref": 0.134016, "crps_new": 0.129728, "crps_diff": -0.004288, "crps_diff_se": 0.000494, "crps_rel_change_pct": -3.199659, "mase_ref": 3.936096, "mase_new": 3.754006, "mase_diff": -0.18209, "mase_diff_se": 0.012138, "mase_rel_change_pct": -4.626155, "series_better_crps": 3694, "series_worse_crps": 1864}

Incremental combined minus emerging-trend-only at origin6: {"n": 9000, "crps_original": 0.13207844392710985, "crps_edited": 0.13123125641763916, "crps_delta": -0.0008471875094706925, "crps_se": 5.826524663792232e-05, "mase_n": 8999, "mase_original": 3.6762534283027626, "mase_edited": 3.639354299532426, "mase_delta": -0.03689912877033633, "mase_se": 0.0019770567762651243}

Pass30 combined synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610       0.26337         0.92340       0.94426      -0.29019
     noisy16      38.901669       0.57684         0.66654       0.68238      -0.49414
     clean32      35.445320       0.34662         1.00353       1.02991      -0.36348
     noisy32      36.143879       0.80090         0.68413       0.73877      -0.29624
flat_noise16      10.315380       0.01511        -0.28534      -0.28514      -0.01295
     onset32       8.141200       4.75803        -0.41195       0.12520      -0.36137
fall_onset32      91.858803      -4.75802         0.41195      -0.12520      -0.36137
 trend_stops      24.159260      -0.00061        -0.00404      -0.00391      -0.01413
        step      20.277889       1.50113         0.03410       0.09345      -0.38909
    last_dip       4.149720      -0.56003        -1.61095      -2.13424      -0.43308

New control limitation: pass30 recent step (24 flat values then 8 shifted values) median shift +1.501; last-dip example worsens by -.560. Pass34/35 internals isolate possible contributors. The flat-noise internal control has length20, versus length16 in the earlier probes.

Synthetic-control refinement, no practice loss used: retain emerging neurons only if |step attribution| < .5*|onset attribution| and dip attribution > -.5*|onset attribution|. Keep the five independently tested noise neurons. Retained groups: {"17": [286, 412, 736, 740, 754, 850, 1116, 897], "18": [160, 412, 479, 721, 859, 1113, 792], "19": [39, 192, 199, 499, 1201, 166, 572, 635]}. Strength remains8. Saved candidate_refined_8.

Pass37 narrower23-neuron repair: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.134496, "crps_diff": -0.006757, "crps_diff_se": 0.000286, "crps_rel_change_pct": -4.783628, "mase_ref": 3.983734, "mase_new": 3.762783, "mase_diff": -0.220951, "mase_diff_se": 0.00665, "mase_rel_change_pct": -5.546329, "series_better_crps": 6047, "series_worse_crps": 2952}

Pass36 narrower synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610       0.25148         0.92340       0.94734      -0.31845
     noisy16      38.901669       0.39321         0.66654       0.68208       0.02909
     clean32      35.445320       0.29768         1.00353       1.03863      -0.28245
     noisy32      36.143879       0.58818         0.68413       0.72974      -0.26220
flat_noise16      10.315380      -0.01158        -0.28534      -0.28562      -0.01875
     onset32       8.141200       3.32412        -0.41195      -0.06793       0.30912
fall_onset32      91.858803      -3.32412         0.41195       0.06793       0.30912
 trend_stops      24.159260      -0.01443        -0.00404      -0.00493      -0.00667
        step      20.277889       0.57629         0.03410       0.05456      -0.02993
    last_dip       4.149720       0.53270        -1.61095      -1.74891       0.58236

Pass38 narrower repair at earlier origins: {"12": {"n": 7435, "crps_ref": 0.12669, "crps_new": 0.12198, "crps_rel_change_pct": -3.71425, "crps_diff_se": 0.00028, "mase_ref": 3.61311, "mase_new": 3.448, "mase_diff": -0.16511, "mase_diff_se": 0.00655}, "18": {"n": 5563, "crps_ref": 0.13402, "crps_new": 0.13045, "crps_rel_change_pct": -2.6603, "crps_diff_se": 0.00032, "mase_ref": 3.9361, "mase_new": 3.8025, "mase_diff": -0.13359, "mase_diff_se": 0.00708}}

Candidate choice before confirmation: prefer full35-neuron combined8/8 over narrower23-neuron alternative, because both CRPS and MASE are better at all three exploration origins. Step overshoot and sharp-dip response remain documented limitations. Next controls use fixed random orthogonal and reversed edits; neither is a candidate.

Orthogonal-direction control: same35 neurons and per-column edit norms as combined8/8; outgoing direction orthogonal to postnorm-scaled trend vector; fixed RNG20261105.

Pass40 orthogonal norm-matched control: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.143755, "crps_diff": 0.002502, "crps_diff_se": 0.000106, "crps_rel_change_pct": 1.771387, "mase_ref": 3.983734, "mase_new": 4.045796, "mase_diff": 0.062062, "mase_diff_se": 0.002328, "mase_rel_change_pct": 1.557893, "series_better_crps": 2816, "series_worse_crps": 6183}

Pass39 orthogonal synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610      -0.05268         0.92340       0.90872      -0.56373
     noisy16      38.901669      -0.10538         0.66654       0.60206      -0.60804
     clean32      35.445320      -0.05586         1.00353       0.99348       0.02965
     noisy32      36.143879      -0.14198         0.68413       0.67657      -0.55992
flat_noise16      10.315380       0.00104        -0.28534      -0.28549       0.00057
     onset32       8.141200       0.40562        -0.41195      -0.21866      -0.09738
fall_onset32      91.858803      -0.40562         0.41195       0.21866      -0.09738
 trend_stops      24.159260       0.03168        -0.00404      -0.00411      -0.00128
        step      20.277889      -0.05382         0.03410       0.03968       0.07739
    last_dip       4.149720       0.26787        -1.61095      -1.66390       0.38139

Reversed-direction control: original minus the full combined8/8 weight delta, same35 neurons. Predicted stronger trend suppression and worse CRPS/MASE.

Pass42 reversed-direction control: {"n": 9000, "crps_ref": 0.141253, "crps_new": 0.159979, "crps_diff": 0.018726, "crps_diff_se": 0.00048, "crps_rel_change_pct": 13.257081, "mase_ref": 3.983734, "mase_new": 4.604853, "mase_diff": 0.62112, "mase_diff_se": 0.012187, "mase_rel_change_pct": 15.591399, "series_better_crps": 2082, "series_worse_crps": 6917}

Pass41 reversed synthetic effects:
     pattern  mean_original  median_shift  slope_original  slope_edited  width_change
     clean16      39.424610      -0.30215         0.92340       0.89993       0.20412
     noisy16      38.901669      -0.66161         0.66654       0.59798      -0.05101
     clean32      35.445320      -0.41808         1.00353       0.97472       0.35081
     noisy32      36.143879      -0.95097         0.68413       0.62417       0.18675
flat_noise16      10.315380      -0.01460        -0.28534      -0.28550       0.01235
     onset32       8.141200      -2.56380        -0.41195      -0.42591      -1.32307
fall_onset32      91.858803       2.56380         0.41195       0.42591      -1.32307
 trend_stops      24.159260      -0.00152        -0.00404      -0.00375       0.02084
        step      20.277889      -1.54974         0.03410      -0.05060       0.20894
    last_dip       4.149720       2.28825        -1.61095      -0.92964       1.32133

Restored candidate_combined_8 after both negative controls. Remaining work: patch-boundary/long-history stress probe, exploration origin24, then freeze before held-out confirmation at origins6,12,18,24,30,36. No further score-guided weight changes planned.

Pass43 transcription note: boundary examples2 and3 were both length33; the intended length31 case was not executed. They produced identical outputs and are not independent evidence.

Pass43 patch-boundary and long-history stress:
       pattern  mean_original  median_shift  slope_original  slope_edited  width_change
        onset8       4.588130       0.91055        -0.36898      -0.27502      -0.01750
       onset16       9.426680       3.13256         0.07207       0.38621      -0.59590
onset33_repeat      10.458120       2.72835         0.15701       0.35854      -0.24423
       onset33      10.458120       2.72835         0.15701       0.35854      -0.24423
       onset64      10.699260       2.25187         0.35909       0.45744      -0.55094
       onset96      10.921220       2.13390         0.42982       0.61485      -0.62349
        step96      19.455730       1.73437        -0.32537      -0.23400       0.13661
       clean96      99.585358      -0.25991         0.99989       0.98608      -0.12008
     impulse32      10.927950       0.43480        -0.32915      -0.32661       0.00747
  dip32_offset     104.149742      -0.57207        -1.61095      -2.14453      -0.12461

Pass44 exploration origin24: {"n": 3567, "crps_ref": 0.116466, "crps_new": 0.113738, "crps_diff": -0.002728, "crps_diff_se": 0.000719, "crps_rel_change_pct": -2.34272, "mase_ref": 3.061116, "mase_new": 2.883289, "mase_diff": -0.177827, "mase_diff_se": 0.015849, "mase_rel_change_pct": -5.809218, "series_better_crps": 2261, "series_worse_crps": 1301}

FROZEN after pass44: candidate_combined_8, 35 neurons, 44800 changed entries across three ff1 tensors. Exact hashes and series split in frozen_manifest.json. Confirmation origins6,12,18,24,30,36. No further candidate adjustments from confirmation data.

HELD-OUT CONFIRMATION {"n": 9379, "crps_original": 0.13747061768621086, "crps_edited": 0.1288014123872451, "crps_delta": -0.008669205298965749, "crps_se": 0.0004007685090995311, "mase_n": 9379, "mase_original": 3.887447053143568, "mase_edited": 3.582224855438164, "mase_delta": -0.30522219770540415, "mase_se": 0.010178745097194316, "pass": 45, "origin": 6, "crps_pct": -6.306224155298404, "mase_pct": -7.85148179596652, "crps_better": 6508, "crps_worse": 2871}

HELD-OUT CONFIRMATION {"n": 7797, "crps_original": 0.12416619772220897, "crps_edited": 0.11780743007446845, "crps_delta": -0.006358767647740499, "crps_se": 0.00039535336781839497, "mase_n": 7795, "mase_original": 3.5772784919616583, "mase_edited": 3.3477731545014673, "mase_delta": -0.22950533746019114, "mase_se": 0.010214339302186962, "pass": 46, "origin": 12, "crps_pct": -5.121174493855938, "mase_pct": -6.415640772053456, "crps_better": 5200, "crps_worse": 2595}

HELD-OUT CONFIRMATION {"n": 5824, "crps_original": 0.13229607054548256, "crps_edited": 0.12698731407243044, "crps_delta": -0.00530875647305214, "crps_se": 0.0005548105677606303, "mase_n": 5820, "mase_original": 3.8941907146638832, "mase_edited": 3.6921090824776486, "mase_delta": -0.20208163218623396, "mase_se": 0.011594121007138428, "pass": 47, "origin": 18, "crps_pct": -4.0127846965999066, "mase_pct": -5.189310103002392, "crps_better": 3841, "crps_worse": 1979}

HELD-OUT CONFIRMATION {"pass": 48, "origin": 24, "n": 3778, "crps_original": 0.12153561116948963, "crps_edited": 0.11796520918505454, "crps_delta": -0.003570401984435094, "crps_se": 0.0005971468805566792, "crps_ratio_se": 0.0005958491295761726, "crps_pct": -2.9377414159344024, "mase_n": 3776, "mase_original": 3.188182153275663, "mase_edited": 3.023033254448455, "mase_delta": -0.1651488988272075, "mase_se": 0.014056907021722196, "crps_better": 2376, "crps_worse": 1400, "mase_pct": -5.18003335090271}

FINAL CONFIRMATION: all 50 passes used; frozen candidate unchanged. CRPS standard errors use ratio influence, matching earlier confirmation. The pass48 fixed-denominator SE was 0.000597147; its consistent ratio SE is 0.000595849. No substantive conclusion changes.
HELD-OUT CONFIRMATION FINAL {"pass": 48, "origin": 24, "n": 3778, "crps_original": 0.12153561116948963, "crps_edited": 0.11796520918505454, "crps_delta": -0.003570401984435094, "crps_se": 0.0005958491295761726, "crps_ratio_se": 0.0005958491295761726, "crps_pct": -2.9377414159344024, "mase_n": 3776, "mase_original": 3.188182153275663, "mase_edited": 3.023033254448455, "mase_delta": -0.1651488988272075, "mase_se": 0.014056907021722196, "crps_better": 2376, "crps_worse": 1400, "mase_pct": -5.18003335090271, "crps_fixed_denominator_se": 0.0005971468805566792}
HELD-OUT CONFIRMATION FINAL {"pass": 49, "origin": 30, "n": 3103, "crps_original": 0.15310519826087948, "crps_edited": 0.14870493329568882, "crps_delta": -0.004400264965190667, "crps_se": 0.0010678793304289213, "crps_ratio_se": 0.0010678793304289213, "crps_pct": -2.8740140865060337, "mase_n": 3101, "mase_original": 4.050563538862943, "mase_edited": 3.7872293096062224, "mase_delta": -0.26333422925672034, "mase_se": 0.015314683796801712, "crps_better": 2184, "crps_worse": 917, "mase_pct": -6.501175126131768, "crps_fixed_denominator_se": 0.0010635250475887227}
HELD-OUT CONFIRMATION FINAL {"pass": 50, "origin": 36, "n": 1451, "crps_original": 0.13254611123532656, "crps_edited": 0.13045926036689992, "crps_delta": -0.0020868508684266005, "crps_se": 0.0009389252994778053, "crps_ratio_se": 0.0009389252994778053, "crps_pct": -1.574433869826282, "mase_n": 1450, "mase_original": 4.384680028666537, "mase_edited": 4.234909966306394, "mase_delta": -0.1497700623601436, "mase_se": 0.017855921245553474, "crps_better": 914, "crps_worse": 536, "mase_pct": -3.415758079973089, "crps_fixed_denominator_se": 0.0009460593370999082}
POOLED RESERVED SERIES {"windows": 31332, "unique_reserved_series": 9379, "crps_original": 0.13260675869755653, "crps_edited": 0.1261305870821189, "crps_delta": -0.00647617161543762, "crps_cluster_se": 0.00022681086995766646, "crps_pct": -4.883741733110435, "mase_windows": 31321, "mase_original": 3.766374033458951, "mase_edited": 3.5273919934722366, "mase_delta": -0.2389820399867147, "mase_cluster_se": 0.0056135907055485535, "mase_pct": -6.345148884940647}

FINAL CHOICE: retain candidate_combined_8 unchanged. All three frozen hashes verified after pass50. Causal and subgroup audits saved in final_causal_results.json and final_origin6_breakdown.json.
