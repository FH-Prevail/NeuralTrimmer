# NeuralTrimmer: context for Claude Code

Written for a future Claude Code session. Read it end to end before touching anything.

## What this is

An LLM agent (default **Sonnet 5.5**, `claude-sonnet-5-5`, through Claude Code headless) edits the weights of a time
series foundation model, **TimesFM 2.5** (`google/timesfm-2.5-200m-pytorch`, 200M, Apache-2.0), to make it better on
one target domain, **with no gradient descent**. It is the time series version of Experiment 8 of "Sparks of
Weight-Space Programming" (Takehi, Teoh, Zhang, Khattab; MIT CSAIL blog post, 2 Nov 2026) (logs: github.com/RikiyaT/lm_understand-logs), where gpt-6-astra edited Qwen3.5-0.8B and took
MATH-500 from 7.9 to 48.1 by removing a "repetition loop" direction from 131,072 weights. A local copy of those logs
is NOT kept in the repo; re-clone if needed (`exp8_math/runs/p50c/turns/t001/prompt.txt` is the prompt we adapted).

The user (Sina) proposed the idea on 2026-11-04 and named it NeuralTrimmer ("trim and adjust weights").

## Why these choices (decided 2026-11-04)

- **Model: TimesFM 2.5, not 3.0.** TimesFM 3.0 (`google/timesfm-3.0-pytorch`, 0.3B) is better on GIFT-Eval but under
  the *TimesFM Non-Commercial License*; 2.5 is Apache-2.0, which matters if the method is later used on partner data.
  3.0 serves as a reference ("better is possible").
- **Target: GIFT-Eval `m4_yearly`** (23,000 annual business/economic series, horizon 6). Reasons:
  1. leakage-free: TimesFM 2.5 was trained on GiftEvalPretrain, which excludes the GIFT-Eval test sets
     (leaderboard flag `testdata_leakage: No`);
  2. real, explainable headroom: on the leaderboard even Auto_ETS beats TimesFM 2.5 here
     (CRPS 0.1110 vs 0.1271, MASE 3.080 vs 3.575), as do TimesFM-3 (0.1137) and Chronos-2 (0.1115);
  3. 23,000 series give tight paired standard errors; forecasting all of them takes seconds;
  4. the headline number is directly comparable with the leaderboard.
  M5 (the user's MetaFiLM data) was rejected for the clean test: M5 is very likely inside GiftEvalPretrain
  (LOTSA), so TimesFM 2.5 has probably seen its test period. CarParts and the sales sets have almost no headroom
  (TimesFM 2.5 within about 5 % of the best reference).
- Reference numbers: `data/leaderboard_m4_yearly.json`.

## The split (`neuraltrimmer/data.py`, seed 20261104)

- **SEALED**: the last 6 values of every series (the official M4 test). Only `evaluate.py` reads
  `data/sealed/`. The forward server never loads it.
- **UNSEEN**: 20 % of series (4,595 of 22,974) never shown in any form. Their sealed windows test transfer to new series.
- **PRACTICE**: the other 18,379 series with the sealed 6 values cut off. All the agent can touch.

## Rules given to the agent (`prompts/task_v1.md`)

Same as the Qwen experiment, adapted: no gradients / training / automatic weight search; no running the model in the
kernel; edits only in `stacked_xf.*` (the 20 transformer layers); the tokenizer and both output heads are refused
(they are TimesFM's input embedding and output layer); no whole-tensor constant multiplication; global knobs are
discouraged. Budget of forward passes (10 / 25 / 50) and 300 Python runs.

## Code

| File | Role |
|---|---|
| `neuraltrimmer/data.py` | download GIFT-Eval m4_yearly, build the split |
| `neuraltrimmer/metrics.py` | GIFT-Eval CRPS (weighted quantile loss) and MASE, paired differences with SE |
| `neuraltrimmer/model.py` | TimesFM 2.5 with edits, GIFT-Eval batching (1,024 in dataset order) |
| `neuraltrimmer/rules.py` | edit scope checks, shared by sandbox and server |
| `neuraltrimmer/server.py` | forward-pass tool: `forecast`, `internals`, `probe` on practice data, GPU |
| `neuraltrimmer/kernel_main.py`, `sandbox.py` | persistent Python kernel inside bubblewrap (no net, no GPU), systemd scope memory cap |
| `neuraltrimmer/harness.py` | the agent loop (Claude Code headless or codex exec backends) |
| `neuraltrimmer/evaluate.py` | sealed evaluation of a run's submitted edit |
| `model_view/` | what the agent sees in `/model`: ARCHITECTURE.md and the model source |
| `scripts/headroom_check.py` | experimenter-side: TimesFM vs AutoETS on practice windows |

## Running the editor agent in isolation

The agent runs from `~/.local/share/neuraltrimmer/agent_home/<run>` (outside every git repo) with
`--tools "" --strict-mcp-config --disable-slash-commands --setting-sources local`, `autoMemoryEnabled: false` and
`CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`. Without the memory switch, the user's personal MEMORY.md index leaked into the
agent's context (checked with a probe on 2026-11-04). `--bare` is not usable: it needs an API key and the user is on
OAuth. What still reaches the agent: generic environment info (date, OS, working dir) and the account email; both
are harmless for the experiment.

## Commands

```
uv run python -m neuraltrimmer.data                                  # build the split (once)
uv run python -m neuraltrimmer.evaluate --original-only              # must reproduce leaderboard 0.1271 / 3.575
uv run python -m neuraltrimmer.harness --run runs/<name> --passes 50 # the agent run (resumable)
uv run python -m neuraltrimmer.evaluate --run runs/<name>            # sealed score of the submitted edit
```

## Status (2026-11-04, first session)

Verified:
- `evaluate --original-only` reproduces the leaderboard **exactly**: CRPS 0.12711, MASE 3.5746.
- `collateral --original-only` reproduces the leaderboard exactly on hospital, us_births/M, saugeen/M,
  covid_deaths, hierarchical_sales/W (CPU run; the rest of the panel not yet run).
- `finetune.diff_forecast` (differentiable copy of the forecast path) matches the library with zero error.
- Headroom on practice windows (origin 6, 18,379 windows, `data/headroom_practice_origin6.json`): AutoETS beats
  TimesFM 2.5 by 12.0 % CRPS / 12.3 % MASE (leaderboard sealed gap: 12.7 % / 13.8 %); largest for 21-32 values
  (one full patch). Failure signature: forecast slope = 0.26 x recent slope while actuals continue at 1.0x
  (trend damping), 72 % of medians below the actuals, 10-90 % interval covers only 52 %.
  This is NOT told to the agent; it found it itself in its first forward pass.
- A dummy edit (zeroing head 3 of layer 10) moved practice CRPS +0.21 % and sealed CRPS +0.23 %: practice
  windows predict the sealed test well. Paired SE on sealed CRPS is about 0.04 % relative.

First run, `runs/s55_max_p50` (Sonnet 5.5, effort max, 50 passes, 13:30-17:56, 350 turns, 297 Python runs):
- Edit: only `stacked_xf.19.ff0.weight` (rows 316, 984) and `stacked_xf.19.ff1.weight` (cols 316/984 = +-omega,
  plus a rank-1 term on all other columns). Two near-dead neurons used as an exactly linear pair
  (silu(z) - silu(-z) = z) that read "series trend minus the model's own forecast" and write a trend-shift
  direction. Since v4 the readout is a closed-form ridge fit against practice futures (allowed by the letter of
  rule (a), "no iterative fitting", but closer to training a linear probe; the input-only v3a gave -15 % practice).
- Agent's evidence: knock-out of 10 "gate" neurons in MLP19 (1236, 696, 706, 192, 343, 1194, 861, 521, 1104, 226)
  +13.0 % CRPS, 30 neurons +18.8 %, 10 control neurons +4.2 %; sign-reversed edit +51.6 %.
- Practice estimate (held-out items, origin 6): CRPS -18.6 %, MASE -20.9 %; length-mix reweighted about -16 %.
- **SEALED** (`runs/s55_max_p50/eval/sealed.json`): CRPS 0.12711 -> **0.11296 (-11.13 %, se 0.00069)**,
  MASE 3.5746 -> **3.1987 (-10.52 %)**; practice series -11.07 %, unseen series -11.39 % CRPS (transfers to new
  series; the practice-window estimate was about 5 points too optimistic, a time effect, not a series effect).
  Every category improves (Demographic -7.2 %, Micro -8.0 %, Finance -12.8 %). Closes 88 % of the CRPS gap and
  76 % of the MASE gap to Auto_ETS. On the FULL GIFT-Eval leaderboard for m4_yearly (163 entries,
  `data/leaderboard_full_m4_yearly.csv`) it moves TimesFM 2.5 from rank 120 to rank 59 (LoRA 10, full FT 21,
  Astra 112, Auto_ETS 41; best zero-shot entry Moirai large 0.1040). CAUTION: `data/leaderboard_m4_yearly.json`
  is a hand-picked subset; an earlier "ranks 3rd" / "beats every leaderboard row" claim came from it and was wrong.

Gradient baselines. LoRA r16 on all stacked_xf matrices (`runs/ft_lora_r16_lr1e-4`, 4.1M trainable numbers,
6 minutes, 3 epochs, early stopping on a 15 % practice dev split): **SEALED CRPS 0.10573 (-16.82 %), MASE 3.0045
(-15.95 %)**, unseen series -16.90 %; rank 10 of 163 on the full leaderboard (ahead of Auto_ETS 0.1110).

Full fine-tuning (`runs/ft_full_lr1e-5`, 196.7M trainable numbers, batch 64, 3 epochs, 7 minutes):
**SEALED CRPS 0.10719 (-15.67 %), MASE 3.0348 (-15.10 %)**, unseen series -15.38 %.

Side effects (`collateral`, CRPS change vs original; the original reproduces the leaderboard exactly on all 11
datasets; restaurant skipped, 797 of 807 series have missing values):

| dataset (n windows) | agent edit | LoRA | full FT |
|---|---|---|---|
| m4_quarterly (24,000) | +6.2 % | -2.7 % | -3.5 % |
| m4_monthly (48,000) | +13.2 % | -1.3 % | -1.4 % |
| m4_weekly (359) | +58.0 % | +3.3 % | +2.3 % |
| m4_hourly (414) | +91.9 % | +6.4 % | +3.3 % |
| hospital (767) | +13.3 % | +3.4 % | +1.2 % |
| covid_deaths (266) | +65.3 % | +19.3 % | +13.8 % |
| hierarchical_sales/W (472) | +17.9 % | +3.5 % | +2.1 % |
| us_births M/W, saugeen M/W (2-20) | +1 to +54 % | +1 to +10 % | -0.5 to +2 % |

Verdict of the first run: the agent's edit is worse than both gradient baselines on the target (-11.1 % vs
-16.8 % / -15.7 %) AND does far more damage elsewhere. It pushes every forecast along its trend whatever the
input; the agent only ever saw yearly data and was not asked to preserve anything. Obvious next version: give the
agent a preservation set (e.g. practice windows from other M4 frequencies) and score collateral, and forbid
fitting readouts against future values (rule (a) tightened).

Second agent run, GPT-6 Astra (`runs/astra_max_p50`, 19:32-20:17, 89 turns, 38 Python runs, 50 passes): 35 neurons
in ff1 of layers 17-19 chosen from synthetic probes only, trend component of their output columns reversed x8
(44,800 entries, rank 1 per tensor), frozen before a confirmation on 9,379 reserved practice series (its numbers
verified exactly). **SEALED CRPS 0.12235 (-3.74 %, se 0.28), MASE 3.504 (-1.98 %), WAPE -3.8 %, unseen -3.72 %.**
Side effects: none worse beyond 2 SE, 3 better (M4 Monthly -1.1 %, Quarterly -0.4 %, Hourly -4.6 %). Worse beyond
2 SE out of 11: Sonnet 8, LoRA 7, full FT 3, Astra 0. On the sealed window actual values carry 0.63 of the recent
trend (practice windows about 1.0): Sonnet overshoots (0.84), Astra matches (0.60), LoRA/full 0.77/0.80.
WAPE (= GIFT-Eval ND[0.5]) added to metrics.py; the original reproduces the leaderboard ND 0.15287 exactly.
Setup of that run: Codex isolation (2026-11-04, codex-cli 0.164.0): `--ignore-user-config --ignore-rules`, web search off,
`project_doc_max_bytes=0`, 20 features disabled (see `CodexBackend.DISABLE` in harness.py). The model still sees
`functions.exec` and `collaboration.*` tool names, but exec fails closed ("code-mode host is disabled"); tool
attempts are logged per turn in `tool_attempts.json`.

Paper (`paper/`, see `paper/README.md`): Springer LNCS for **IDA 2027** (Pisa, 21-23 April 2027; abstract
28 Nov 2026, full paper 5 Dec 2026; 10-12 pages including references; single-blind, so author names stay).
Authors: Mirshahi, Falatouri, Brandtner, Nasseri, Kominkova Oplatkova, Aghdaie (affiliations from the MetaFiLM
paper; Aghdaie's confirmed by Sina on 2026-12-01). The video's credits list only the first five (Sina: no need to change the video). Every number comes from `paper/generated/` (scripts in `paper/scripts/`). Costs: the agents run on the
Claude Code and Codex subscriptions, never on a paid API; report time and tokens, never API prices.

IDA 2027 abstract REGISTERED 2026-11-05 in Microsoft CMT (https://cmt3.research.microsoft.com/IDA2027), **Paper ID 4**,
six authors, all values in `paper/submission/ida2027_cmt_form.md` (local only, not in the public repo). FULL PAPER UPLOADED 2026-12-01 (see the status below); Sina entered his conflict domains and the repo was made public the same day (website: full paper 5 Dec AOE; the
"29 Nov 13:00 CET" shown in CMT was the abstract deadline, editing was still open on 1 Dec). The AI-use paragraph stays where it is (Sina's decision, 2026-11-05; wording after the revision confirmed by him on 2026-12-01; IDA's FAQ makes the disclosure mandatory). Nothing is open for the submission.

## Status (2026-12-01): paper revised before the full-paper upload

`paper/main.pdf` (12 pages) was checked against the logs, reviewed twice by Codex (gpt-6.1-sol, reports in
`~/.local/share/neuraltrimmer/review/`) and revised; details in `paper/README.md` ("Revision of 1 December 2026").
**Uploaded to CMT on 2026-12-01, 17:17 CET** (Paper 4: `main.pdf`, 501,813 bytes, sha256 `4582f375c0b0f835...`,
downloaded again from CMT and hash-checked; abstract replaced with the revised one in
`paper/submission/ida2027_cmt_form.md`). CMT keeps one file: if `main.pdf` changes before the deadline, upload again.
How: a separate Brave window with a scratch profile (`--remote-debugging-port`, own `--class`), Sina logs in there,
Playwright attaches over CDP; his own browser window cannot be driven.
IDA deadline checked on ida2027.eu: 5 Dec 2026 AOE, no extension. Facts found on 2026-12-01 that correct the log above:

- **Sonnet run and rule (a).** The agent regressed its readout on practice FUTURE values from pass 11 on: iterative
  `HuberRegressor` at turn 140 (candidate v3b-1), closed-form ridge from pass 25 ("to stay clearly inside the
  'analysis, not training' rule", turn 211); it also predicted candidates' CRPS offline from recorded activations
  (partial simulation, rule (b)). The paper no longer says "within the letter of the rule".
- **Retrospective sealed scores of its saved candidates** (`paper/scripts/retro_candidates.py`,
  `paper/data/sonnet_candidates.csv`; best_1 = v2, best_2 = v3a, best_3 = v3b-1, best_4 = v4b, best_5 = submitted,
  each verified against the forecasts saved in its forward pass): v2 -8.0 %, **v3a -11.8 %** (no regression on
  targets; 0.6 points better than the submitted edit, SE 0.3), v3b -10.2 %, v4b -11.1 %, submitted -11.1 %. Fitting
  raised practice gains 15.0 -> 19.3 % and nothing on the sealed test. v3a's side effects are almost as bad
  (`paper/data/retro/collateral_sonnet_v3a.json`: Monthly +8.6 %, Hourly +73.3 %), so the damage is in the mechanism.
- **History length** (`paper/data/sealed_by_length.csv`): gains come from series with <= 32 values; for the 6,174
  series with 33-48 values Sonnet is +2.7 % (SE 1.2) and Astra +9.6 % (SE 0.7) WORSE, LoRA/full still -3.3/-2.7 %.
  There the original model already carried 0.57 of the trend, actual values 0.47. Astra also worsens Micro (+3.5 %).
- **Reference without weight edits** (`paper/data/drift_correction_baseline.csv`): unedited forecast + 0.85 x mean
  yearly change per step (constant chosen on practice origin 6): practice -12.9 %, sealed -5.9 % (SE 0.3), and +7.2 %
  on the 33-48 group. Sonnet's edit gains about twice that on the sealed test, Astra's less.
- **Astra tokens**: codex usage counters are cumulative per thread; correct totals are 4.17M input / 57,883 output
  (not 66.0M / 1.11M). Fixed in `paper/scripts/export_data.py`.
- The Sonnet agent's "+4.2 %" for the hidden-readout-only ablation is correct on windows with context >= 13 (+2.1 %
  on all 18,000); the earlier claim that it had mixed up numbers was wrong.
- TimesFM 2.5 stores 231,289,280 parameters (196,715,200 in `stacked_xf`); its card lists GiftEvalPretrain, Wikimedia
  pageviews, Google Trends and synthetic data. Side-effect SEs are over windows; us_births and saugeen are one series each.
- Related work by 2026-12-01: about ten arXiv follow-ups to the Sparks post (WeightBench 2611.18553, IWIBench
  2611.08647, tabular FMs 2611.20174, EEG/ECG 2611.13758, ICL vs fine-tuning 2611.26841, ...); none edits a forecasting
  model. TSFM steering/ablation existed before (Wilinski et al. ICML 2025, Bao et al. 2602.01605).

Repository: PUBLIC GitHub `FH-Prevail/NeuralTrimmer` since 2026-12-01. It is a fresh repository with a rewritten
history: at Sina's request `paper/submission/` (CMT form sheet with the co-authors' e-mail addresses) and one
co-author address in a LaTeX comment were removed from every commit before publishing; `paper/submission/` is now
local only and ignored, so never `git add -f` it. The old repository with the full history stays private as
`FH-Prevail/NeuralTrimmer-private-archive` (earlier name: foundation_models_tunning); a bundle of it and a copy of the
folder are in `~/.local/share/neuraltrimmer/backup/`. No secrets were found in files or history (scan of 2026-12-01).
Before pushing anything new, remember it is public at once. (This folder is its own git repo; commits as
Sina / sina.mirshahi@fh-steyr.at via `git -c`, no AI co-author trailer). `.gitignore` keeps transcripts, notes,
submitted edits and results; drops `.venv`, downloaded data, agents' intermediate files and fine-tuned tensors.

Explainer video: `animation/` (Remotion 4.0.536, React 18.3.1; voice-over by local Kokoro TTS, `animation/tts/`; numbers from `animation/src/data.json`, written by
`animation/scripts/export_data.py` from `paper/data`). Render: `cd animation && npm install && npm run render`.

Note: another Claude session (neuraltrimmer-b1) briefly worked in this folder on 2026-11-04 and left
`data/gift_eval/solar/10T` (not used by this code; left untouched).
