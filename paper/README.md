# NeuralTrimmer paper

Paper for **IDA 2027** (Pisa, 21-23 April 2027; abstract 28 Nov 2026, paper 5 Dec 2026 AOE; Springer LNCS, 10-12
pages including references, single-blind): `main.pdf` (12 pages), source `main.tex`, bibliography `refs.bib`, class
`llncs.cls`. Registered in CMT as Paper ID 4; full paper uploaded on 2026-12-01 (the form values are kept outside the
public repository).

Numbers in the text and tables come from `generated/numbers.tex` and `generated/tab_*.tex`, which are written from
`data/` by a script. Do not type numbers into `main.tex` if a macro can carry them: change the data or the scripts
and rebuild. The numbers still typed in `main.tex` (Section 4: what the agents measured in their own forward passes;
the fine-tuning settings) were checked against `data/agent_forward_passes.csv` and the run logs on 2026-12-01.

## Rebuild

From the project root (`NeuralTrimmer/`), after all runs and evaluations are finished:

```
uv run python paper/scripts/forecasts.py          # GPU, a few minutes: every method's forecasts -> data/raw_forecasts/
uv run python paper/scripts/export_data.py        # tables from the run folders -> data/*.csv
uv run python paper/scripts/retro_candidates.py   # GPU, 1 min: Sonnet's saved candidates on the sealed test (retrospective)
uv run python -m neuraltrimmer.collateral --edits runs/s55_max_p50/work/best_2 \
       --out paper/data/retro/collateral_sonnet_v3a.json --chunk 64   # GPU, 10 min: side effects of the pass-10 candidate
uv run python paper/scripts/make_figures.py       # figures/*.pdf (+ .png previews), data/raw_metrics_by_origin.csv,
                                                  # data/sealed_by_length.csv, data/sealed_location_shift.csv,
                                                  # data/drift_correction_baseline.csv
uv run python paper/scripts/make_numbers.py       # generated/numbers.tex, generated/tab_*.tex
cd paper && latexmk -pdf main.tex
```

## Folder

| Path | Content |
|---|---|
| `main.tex`, `refs.bib` | the paper |
| `generated/` | LaTeX macros and tables written by `make_numbers.py` |
| `figures/` | all figures, PDF for the paper and PNG previews |
| `data/sealed_summary.csv` | sealed M4 Yearly test: CRPS, MASE, paired changes with standard errors, practice vs. unseen series |
| `data/sealed_by_category.csv` | the same by M4 category |
| `data/leaderboard_m4_yearly.csv` | GIFT-Eval leaderboard row m4_yearly/A/short plus our models |
| `data/collateral.csv` | side effects on 11 other GIFT-Eval datasets (original reproduces the leaderboard) |
| `data/agent_runs.csv` | per agent: turns, Python runs, passes, hours, tokens, blocked tool attempts |
| `data/agent_forward_passes.csv` | every forward pass of both agents with its practice result and our label |
| `data/edit_stats.csv` | how much each method changed: tensors, layers, entries, relative size, rank |
| `data/finetune_runs.csv`, `data/finetune_curves.csv` | gradient baselines: settings and dev curves |
| `data/raw_metrics_by_origin.csv` | CRPS, MASE, WAPE of every method on the sealed test and practice origins 6-15 |
| `data/sealed_by_length.csv` | sealed test (and practice origin 6) by length of the series history: CRPS change, SE, trend carried forward |
| `data/sealed_location_shift.csv` | how much of each sealed gain a pure shift of the median explains; mean interval widths |
| `data/sonnet_candidates.csv` | the Sonnet agent's five saved candidates on the sealed test, scored in retrospect (`retro_candidates.py`) |
| `data/retro/collateral_sonnet_v3a.json` | side-effect panel of the Sonnet agent's pass-10 candidate (the last one before it fitted on target values) |
| `data/drift_correction_baseline.csv` | a one-constant drift correction of the unedited forecasts (no weight edit) on practice and sealed windows |
| `data/behaviour_sealed.csv` | trend carried forward, interval coverage, medians below actual (sealed test) |
| `data/raw_forecasts/` | quantile forecasts of every method (float32, large; regenerate with `forecasts.py`) |
| `data/headroom_practice_origin6.json` | TimesFM 2.5 vs. AutoETS on practice windows (before any edit) |
| `scripts/` | the scripts above and `common.py` (methods, labels, colours) |

Agent transcripts are in `../runs/<run>/turns/t###/` (prompt and answer of every turn), with
`tool_calls.jsonl` (every Python run and forward pass with its output) and `work/notes.md` (the agent's notebook).

## Revision of 1 December 2026

The draft of 5 November was checked against the logs and reviewed independently (Codex, twice) before the full-paper
upload. What changed, and why:

- **Related work.** About ten follow-ups to the Sparks post appeared on arXiv in November 2026, and interpretability
  and steering of time series foundation models had been studied before (Wiliński et al., ICML 2025; Bao et al.
  2026). The sentence "editing them by hand has not been studied" was replaced by an accurate positioning; nine
  references added (each read on its arXiv page), six dropped for space. No one has edited a forecasting model this
  way yet.
- **The Sonnet run and the rules.** The transcript shows that the agent regressed its readout on practice target
  values from pass 11 on: first with an iterative Huber regression (turn 140), from pass 25 with closed-form ridge
  ("to stay clearly inside the 'analysis, not training' rule", turn 211), and that it predicted candidates' scores
  offline from recorded activations. The draft had called this "within the letter of the rule"; the paper now says
  the run did not keep to the rules.
- **Retrospective scores of the saved candidates** (`data/sonnet_candidates.csv`). The pass-10 candidate (v3a, no
  regression on target values) reaches -11.8 % on the sealed test, the submitted edit -11.1 %: the fitting raised
  practice gains from 15.0 to 19.3 % and bought nothing on the sealed test. The headline numbers are unchanged; the
  submitted edit stays the scored one.
- **History length** (`data/sealed_by_length.csv`, Fig. 3). Both agent edits make the 6,174 series with 33 to 48
  values worse (Sonnet +2.7 %, Astra +9.6 %); the gains come from series with at most 32 values. Astra's edit also
  worsens the Micro category (+3.5 %). The draft did not report either.
- **Corrections.** Astra's token counts were summed from cumulative counters (1.11M output tokens; correct: 0.06M).
  The draft said the Sonnet agent's report was wrong about one ablation (+4.2 %); the agent's number is right on the
  windows it used. Practice signature 73 % / 53 % (not 72 / 52), input-readout ablation -15.5 % (not -15.6),
  TimesFM 2.5 stores 231M parameters, its training data are more than GIFT-Eval's corpus, "early stopping" was
  checkpoint selection, the Sparks post does not use MMLU-Pro/GPQA as side-effect checks, the rule is quoted exactly.
- **Claims.** "Harmless", "harms nothing", "found why", "localised the responsible circuitry", "not overfitting to
  series but to time" and the leaderboard ranks are now stated with their limits; one run per agent is said up front.
- **Figures and tables.** The side-effect bar chart became Table 2 (exact values, marks for two standard errors, note
  on the four single-series panels); the behaviour figure and the knock-out figure made room for Fig. 3 (history
  length), their numbers are in the text; the practice figure shows the retrospective sealed scores.

- **A reference without weight edits** (`data/drift_correction_baseline.csv`, written by `make_figures.py`): moving
  the unedited forecasts by 0.85 times the series' mean yearly change per step (constant chosen on the practice
  window before the test) gains 12.9 % on practice and 5.9 % on the sealed test, half of the Sonnet edit's gain and
  more than Astra's.
- **Second review round.** Codex re-checked the revision (all new numbers, Table 2 and the ten new references
  confirmed) and asked for more careful wording: "violating" the rule instead of "straining" it, no causal reading of
  the retrospective scores, the practice shortfall as "consistent with" a shift in time, exact definitions of the
  trend measure and of the window origin, and fairer descriptions of MAIA, Bao et al., and Skianis and Likas. Done.

The review reports are outside the repository (`~/.local/share/neuraltrimmer/review/`: `codex_review.md`,
`codex_review2.md`). Codex's last overall rating was "borderline" before the second set of fixes; its remaining
structural points are one run per agent and one target dataset, which only new agent runs can change.

## Before submission

- [x] Page limit and template: 10-12 pages LNCS including references (ida2027.eu, checked 2026-12-01); the paper has 12.
- [x] Names and order of the authors confirmed by Sina (2026-11-05).
- [x] Affiliation of A. Aghdaie: confirmed by Sina on 2026-12-01. ORCIDs are optional and not added.
- [x] Paragraph "Use of AI tools" (it also mentions that Claude Code and Codex were used to check and edit the
      manuscript): wording and place confirmed by Sina on 2026-12-01. IDA requires the disclosure ("Use of LLMs for
      editing, polishing, and coding is permitted, but must be disclosed in the methods section").
- [x] Replace the abstract in CMT (Paper ID 4) with the revised one and upload `main.pdf` (done 2026-12-01; the file
      stored in CMT was downloaded again and is identical to `main.pdf`).
- [x] Make https://github.com/FH-Prevail/NeuralTrimmer public (done 2026-12-01; cited in the paper; transcripts were
      checked for personal data on 2026-11-04 and the whole history for credentials on 2026-12-01: none found; the
      submission form sheet with the co-authors' e-mail addresses was taken out of the repository and its history).
