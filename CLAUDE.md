# CLAUDE.md

Guidance for coding agents working in this repo.

## Goal

Build a model that names **One in a Krillion** answers to Krillion daily prompts in one shot:
a real, accepted answer that almost nobody else gave. The near-term proxy goal is a higher game score
than prompting the base model, without the model inventing answers.

## Read first

- `GOAL.md` and `agents/logbook.md`: the standing goal, and the full record of work, oldest first, latest results at the end.
- `agents/plans/README.md`: plans and results for each training type. `agents/overview.md`: project map.
- `agents/krillion-game.md`: the game's rules, tiers, matching and dataset facts, each labeled by source. Link to it
  instead of restating rules, and update it first when a game fact changes.
- `agents/next_steps.md`: the current plan (Dec 17; `GOAL.md` says to update it at each milestone).
- `README.md`: overview, results table, how to reproduce.

## Game facts the code relies on

Short version; sources, measurements and open questions are in `agents/krillion-game.md`.

- Each prompt has an answer sheet of accepted answers with a tier and score:
  `plankton` 10, `tooclever` 15, `schooler` 30, `rare` 60, `deepcut` 85, `krillion` 100.
- Tiers are set by the game before anyone plays, not counted from players, and the 100-point gem is hand-picked
  (`GOAL.md`, "Corrections"; `agents/krillion-game.md`). On held-out sheets ~96.5% of accepted answers are
  `deepcut`, and each prompt has only **1-2** `krillion` answers out of ~13,000. So any obscure valid answer
  scores 85; 100 means hitting a single needle.
- The public sheets lack the game's hidden aliases, so `SheetMatcher` undercounts valid answers. Treat
  "invalid" rates as upper bounds and hand-audit misses before concluding a model invents.

## Layout

- `krillion/data.py`: loads `data/raw/krillion-answers.jsonl.gz` (daily mode only) into `Sheet`s; date-based splits.
- `krillion/match.py`: `normalize` and `SheetMatcher`, an emulation of the game's autocorrect.
- `krillion/prompts.py`: system prompts (`plain`, `obscure`), chat messages, output cleaning.
- `scripts/download.py` → `scripts/prepare.py` → `mlx_lm.lora` → `scripts/evaluate.py` → `scripts/compare.py`;
  `scripts/audit_sample.py` dumps misses for hand-labeling.
- `scripts/daily.py` (`krillion/daily.py`, `configs/daily.json`): tests tracked models on each new day's prompts;
  see `agents/ideas/daily-tracking.md`. Our December data is player counts, not official sheets, so its metrics differ.
- `configs/lora.yaml`: LoRA config (Qwen2.5-1.5B-Instruct, rank 16, all attn+MLP projections, 16 layers).
- `data/splits.json` (committed): train Jul 16-Oct 31, val Nov 1-10, test Nov 11-30 2026.
- Gitignored, local only: `data/raw/`, `data/sft/`, `adapters/`, `results/*.jsonl`, `results/*.log`.
  Commit `results/*.summary.json` and `results/*.audit.jsonl`.

## Commands

```bash
. .venv/bin/activate                     # Python 3.12, uv-managed; MLX: Apple GPU on the Mac, NVIDIA GPU on Vista (vista/README.md)
pytest -q                                # matcher tests
python scripts/evaluate.py --name NAME [--adapter adapters/X] [--style obscure] [--limit 32]
python scripts/compare.py [NAME ...]
python scripts/daily.py [--review]       # answer new days (or review misses); see results/daily/view.html
python scripts/daily_schedule.py install # on the Mac: run daily.py when the dataset has new data
python scripts/audit_sample.py NAME      # then hand-label results/NAME.audit.jsonl
```

A full eval (128 prompts × 17 generations) takes ~1-1.5 min on the base model. Use `--limit` for quick checks.

## Rules

- **Never evaluate on train data, and never tune on `test`.** Use `val` for choices; `test` is for reported numbers.
  The split is by date and drops held-out prompts whose sheet overlaps ≥50% with a training sheet; keep it that way.
- Report bootstrap CIs (the harness does). At 128 prompts most game-score differences are within noise;
  say so rather than calling a winner.
- A new run gets a unique `--name`; don't overwrite earlier results.
- Measure validity, not only points: a model that scores higher per valid guess by inventing more is not progress.
- The dataset comes from github.com/Microhx/krillion-answers (daily counts from Dec 15: shosamane/krillion-responses, no license); read its DATA-NOTICE.md before publishing
  anything derived from it. Don't commit raw data or answer sheets.

## Audit labels

`results/*.audit.jsonl` hand labels for misses:
- `I` invented (not a real thing, or not a valid answer)
- `W` wrong: a real thing that doesn't fit the prompt
- `F` format: a valid answer buried in a sentence or a list
- `A` alias: a valid answer the public sheet spells differently

## Git and GitHub

- The Mac and Vista stay in step through pull requests. Push your own branch, open a pull request, and pull `main` on both
  sides after it is merged. Never push to `main`, and never force-push.
- The repo is public. Never commit data, answer sheets, weights or keys.
- The unattended runner (`scripts/iterate.py`) still never pushes.

## Logbook

Document each new idea under `agents/ideas/` and link it from `agents/logbook.md`.
Before testing, record the hypothesis, expected effect, cost and method. Use a
separate local branch and worktree per idea. Append a dated entry
for each attempt with run names, results, failures, conclusions and next steps.
For scheduled runs follow `scripts/iteration_goal.md`. The runner collects the
idea note and handoff from the assigned worktree.
