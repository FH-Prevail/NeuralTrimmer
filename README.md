# NeuralTrimmer

Can an LLM agent make a time series foundation model better by editing its weights directly, without gradient
descent? NeuralTrimmer gives an agent (Claude Sonnet 5.5 through Claude Code, or GPT-6 Astra through Codex) the
weights of **TimesFM 2.5** (`google/timesfm-2.5-200m-pytorch`), a sandboxed Python kernel and a budget of forward
passes, and asks it to improve forecasts of **GIFT-Eval M4 Yearly** through targeted, explained edits. The result is
compared with LoRA and full fine-tuning on the same data, on the sealed test and on eleven other GIFT-Eval datasets.

The time series counterpart of Experiment 8 of "Sparks of Weight-Space Programming" (Takehi, Teoh, Zhang and
Khattab, 2026; rikiyat.github.io/blog/weight-space-programming, logs: github.com/RikiyaT/lm_understand-logs).

## Results (sealed M4 Yearly test, 22,974 series)

| Model | CRPS | MASE |
|---|---|---|
| TimesFM 2.5 | 0.1271 | 3.575 |
| + edit by Claude Sonnet 5.5 (2 neurons, one MLP) | 0.1130 | 3.199 |
| + edit by GPT-6 Astra (35 neurons, layers 17-19) | 0.1224 | 3.504 |
| + LoRA r=16 | 0.1057 | 3.004 |
| + full fine-tuning | 0.1072 | 3.035 |
| AutoETS (GIFT-Eval leaderboard) | 0.1110 | 3.080 |

Side effects on 11 other GIFT-Eval datasets (worse by more than two standard errors): Sonnet's edit 8 (M4 Monthly
+13 % CRPS, M4 Hourly +92 %), LoRA 7 (small), full fine-tuning 3, Astra's edit none. WAPE is in `paper/`.
Full numbers, figures and the paper draft: [`paper/`](paper/) (`paper/main.pdf`).

## Layout

| Path | Content |
|---|---|
| `neuraltrimmer/` | data split, metrics, model wrapper, edit rules, forward-pass server, sandboxed kernel, agent harness, sealed evaluation, side-effect panel, fine-tuning baselines |
| `prompts/task_v1.md` | the task given to the agents |
| `model_view/` | what the agents see in `/model` (architecture notes, model source) |
| `runs/<run>/` | `s55_max_p50` (Sonnet 5.5), `astra_max_p50` (GPT-6 Astra), `ft_*` (fine-tuning); each run: `turns/t###/` (every prompt and answer), `tool_calls.jsonl` (every Python run and forward pass with output), `work/notes.md` (the agent's notebook), `work/edited/` (the submitted edit), `eval/` (sealed and side-effect scores) |
| `paper/` | paper draft, figures, data tables and the scripts that produce them |
| `animation/` | narrated explainer video, 3.7 min (Remotion + local Kokoro TTS): idea, experiment, results, conclusion; `animation/out/neuraltrimmer.mp4` |
| `CLAUDE.md` | working notes: decisions, verified numbers, status |

## Commands

```
uv sync
uv run python -m neuraltrimmer.data                                   # download M4 Yearly, build the split
uv run python -m neuraltrimmer.evaluate --original-only               # must reproduce the leaderboard (0.1271 / 3.575)
uv run python -m neuraltrimmer.harness --run runs/<name> --passes 50  # an agent run (resumable); --backend codex --model gpt-6-astra
uv run python -m neuraltrimmer.evaluate --run runs/<name>             # sealed score of the submitted edit
uv run python -m neuraltrimmer.collateral --run runs/<name>           # side effects on 11 other datasets
uv run python -m neuraltrimmer.finetune --out runs/ft_lora --mode lora --lr 1e-4   # gradient baseline
```

Not in the repository (rebuilt by the commands above): the Python environment, downloaded data, the sealed split,
the agents' large intermediate files and the fine-tuned tensors (about 790 MB each).
