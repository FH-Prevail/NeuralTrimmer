# NeuralTrimmer paper

Draft for **IDA 2027** (Pisa, 21-23 April 2027; abstract 28 Nov 2026, paper 5 Dec 2026; Springer LNCS, 10-12 pages
including references, single-blind): `main.pdf`, source `main.tex`, bibliography `refs.bib`, class `llncs.cls`.

Every number in the text and tables comes from `generated/numbers.tex` and `generated/tab_*.tex`, which are
written from `data/` by a script. Do not type numbers into `main.tex`: change the data or the scripts and rebuild.

## Rebuild

From the project root (`NeuralTrimmer/`), after all runs and evaluations are finished:

```
uv run python paper/scripts/forecasts.py          # GPU, a few minutes: every method's forecasts -> data/raw_forecasts/
uv run python paper/scripts/export_data.py        # tables from the run folders -> data/*.csv
uv run python paper/scripts/make_figures.py       # figures/*.pdf (+ .png previews), data/raw_metrics_by_origin.csv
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
| `data/behaviour_sealed.csv` | trend carried forward, interval coverage, medians below actual (sealed test) |
| `data/raw_forecasts/` | quantile forecasts of every method (float32, large; regenerate with `forecasts.py`) |
| `data/headroom_practice_origin6.json` | TimesFM 2.5 vs. AutoETS on practice windows (before any edit) |
| `scripts/` | the four scripts above and `common.py` (methods, labels, colours) |

Agent transcripts are in `../runs/<run>/turns/t###/` (prompt and answer of every turn), with
`tool_calls.jsonl` (every Python run and forward pass with its output) and `work/notes.md` (the agent's notebook).

## Before submission

- [ ] Check the IDA 2027 page limit and template when the regular-track page is online (the draft is 12 pages,
      the 2026 limit; trim if 2027 is stricter).
- [ ] Resolve every red `[TODO]` / `[TBD]` in the PDF and the `TODO` notes in `refs.bib`.
- [ ] Co-authors confirm names, order and affiliations (taken from the MetaFiLM paper); add ORCIDs.
- [ ] The AI-use statement required by the venue.
- [ ] Public repository for harness, transcripts and data (the transcripts contain no personal data; check the
      account e-mail does not appear in any `run_*.json`).
