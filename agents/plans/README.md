# Plans and experiments by training type

As of 2026-12-13, 13:20 PT. Each doc covers one kind of training or model work: the plan, every experiment run with
run names and numbers, what we learned, and what comes next. The sections below group the docs by status. A doc
appears twice when part of it is finished and part isn't.

The sources are `agents/logbook.md` (entries 001-015, then dated entries from Dec 12), the Codex
experiment record `agents/ideas/20261212-195931-e8b05968.md`, the `goal-learn-game` branch logbook (entries
011-013), the idea notes in the `sft-high-scale` and `grpo-7b` worktrees, `results/LEDGER.jsonl` and the
committed `results/*.summary.json` files.

## In progress

| Track | Doc | What's running | When |
|---|---|---|---|
| Feasibility gate: do bigger untouched models know the gems? (`GOAL.md` item 2) | [base-models.md](base-models.md) | Qwen3-14B done, and it fails the gate: gem_recall@32 0 of 84 dev prompts (7B: 1), gem-rank recall@10 2.4% (bar 15%), median gem percentile 32.7% vs the 7B's 34.6%. Qwen3-30B-A3B gem rank (`q30b_base_gem_rank84`) started 14:58 | The gate's result, pass or fail, goes to the human before items 3-6 start |
| Does a bigger model invent less after `sft_high`? (`sft-high-scale`) | [sft.md](sft.md) | All six dev runs done Dec 14. Valid: 1.5B 44.9% → 8.5%, 7B 61.2% → 15.3%. Game pts: 7B 18.5 → 34.3, 1.5B unchanged | Hand-labeled invention audit (6 × 30 misses), then the decision rule. Requested by the human; off the gem agenda |

Both jobs are on the GPU at once, against `GOAL.md`'s one-job rule. The risk of a Metal out-of-memory crash rises
when the 7B training starts, around 13:45-14:00.

## Pending: planned, waiting on a gate or a date

| Track | Doc | Waiting on | State |
|---|---|---|---|
| Goal-conditioned RL with hindsight experience replay (HER) | [goal-conditioned-rl.md](goal-conditioned-rl.md) | Measure training `gem_recall@32` against the 10% RL gate | Next in this track. Compare answer selection with and without HER on identical candidate sets. |
| M0 test baseline of `q7b4_rft_list_it100` | [evaluation.md](evaluation.md) | Test lock, until after Dec 19, 17:40 PT | Dev and val numbers exist. Regenerate the lost val 40-miss invention export in the same run |
| Gem-weighted RFT (`GOAL.md` item 4) | [rejection-sampling.md](rejection-sampling.md) | Feasibility gate | Code exists; RFT made the best model so far |
| Fine-tuning a model bigger than 7B | [bigger-models.md](bigger-models.md) | Gate must pass | New plan, Dec 13 |
| Reasoning traces (`GOAL.md` item 5) | [reasoning-traces.md](reasoning-traces.md) | Feasibility gate | New plan, Dec 13. Idea note: [ideas/reasoning.md](../ideas/reasoning.md) |

## Paused or stopped

| Track | Doc | Why it stopped | What restarts it |
|---|---|---|---|
| Preference tuning (DPO, SimPO), `GOAL.md` item 3 | [preference-tuning.md](preference-tuning.md) | Started Dec 13: 8,620 pairs and a 5-step smoke adapter, no eval. Held when the gate was put first | Gate result. The "own valid over own invented" pairs still need building |
| RL (GRPO, Dr. GRPO), `GOAL.md` item 6 | [rl.md](rl.md) | `GOAL.md` defers RL until the model samples gems. Dr. GRPO on the 7B was set up on Dec 13 (`grpo-7b` worktree) and deferred to the runner without running | gem_recall@32 ≥ 10% on train prompts. No tool measures that yet, and the reward has open gaps; see "Before RL restarts" in [rl.md](rl.md) |
| Codex 24/7 runner | [evaluation.md](evaluation.md) | Manually paused at 12:19 Dec 13. Its last five sessions built restart, recovery and ledger tooling, which `GOAL.md` now forbids | The human unpauses it; its next task is the gate |
| Tool and retrieval agent | [wiki-tool-agent.md](wiki-tool-agent.md) | Out of scope: `GOAL.md` allows no tools at inference | Only a change to `GOAL.md` |
| Knowledge-base player | [knowledge-base-player.md](knowledge-base-player.md) | Out of scope: scaffolding at inference. +3.0 [-2.8, 8.9] on test, within noise | Only a change to `GOAL.md` |

## Done exploring

| Track | Doc | Outcome |
|---|---|---|
| Goal-conditioned Wikipedia search, 7B | [goal-conditioned-rl.md](goal-conditioned-rl.md#goal-conditioned-wikipedia-exploration) | Under the Deep Cut goal, adaptive search found qualifying titles on 38/84 dev prompts versus 29/84 for fixed search. First-answer hits were 10 versus 12, with no clear winner. No gem hits. |
| Plain SFT on sheet answers, 1.5B (`sft_all`, `sft_high`) | [sft.md](sft.md) | Negative. Validity fell from 51% to 13% and about 61% of guesses were invented |
| Base models and prompts, 1.5B and 7B | [base-models.md](base-models.md) | Baselines set. The 7B knows more; the obscure prompt trades validity for rarity; the gem sits near the 35th percentile of its sheet |
| Answer-time ranking by low log-probability | [base-models.md](base-models.md) | Negative: list sum -12.46 [-24.34, -0.25]. It picks invented strings as often as rare real ones |
| RFT on the 1.5B (plain, list) and 7B (list) | [rejection-sampling.md](rejection-sampling.md) | Best recipe. `q7b4_rft_list_it100`: 44.8 game pts on val, 0 gems on dev prompts it never saw |
| Clean 7B control, `m0_clean_pilot_01` | [rejection-sampling.md](rejection-sampling.md) | No change from base on any metric. 16 updates was too few |
| GRPO v1 and Dr. GRPO v1, 1.5B | [rl.md](rl.md) | v1 collapsed to one common guess. Dr. GRPO raised list max to 41.4 but game pts fell from 36.2 to 31.1 |
| Shallow-feature gem probe | [evaluation.md](evaluation.md) | Negative: the gem ranked first for 0 of 61 val prompts |
| M0 instruments: dev split, first-answer metrics, gem rank, ledger, latency, contamination audit | [evaluation.md](evaluation.md) | Done apart from the test baseline above |

## Not started

| Idea | Doc | Note |
|---|---|---|
| Steering vector toward gems | [steering-vector.md](steering-vector.md) | New plan, Dec 13. Not on the `GOAL.md` agenda; needs the human's go-ahead, and a ruling on whether a steered model counts as a deliverable. Stage 0 is a probe that takes about 10 GPU minutes |
| Expert iteration (several RFT rounds) | [rejection-sampling.md](rejection-sampling.md) | Only after one round improves dev |
| Qwen3-8B as a same-family control for the bigger-model comparison | [bigger-models.md](bigger-models.md) | Not in the local cache; needs the human's OK to download |
| Few-shot terse prompt as a fairer base baseline | [base-models.md](base-models.md) | 30% of base misses were real answers wrapped in sentences |
| Hot/cold typing assistant from log P(answer) | [base-models.md](base-models.md) | Helps a human player; doesn't serve the gem goal |

## Worth a look

Loose ends from the logbooks that affect what runs next.

1. **No full-size clean 7B RFT exists.** Every adapter trained on all of train is contaminated on dev (36 of the 84
   dev prompts were in the champion's training data), and the clean pilot had only 16 updates. DPO, gem-weighted
   RFT, reasoning traces and the bigger-model fine-tune all need a 7B RFT trained on the 657 dev-train prompts as
   their control. It's needed whichever way the gate goes: as the base for items 3-5 if the gate fails and the human
   keeps the 7B, or as the control in [bigger-models.md](bigger-models.md) if it passes. Sampling took about 85
   minutes on Dec 4; training should take about an hour.
2. **The champion has never been run on test.** Its best numbers are on val, with a checkpoint picked on val loss.
3. **Two invention-label files were lost on Dec 13** (`k62_hist84`, `k63_hist61`), so the 6.4% val invention figure
   has no saved labels behind it until the test baseline regenerates them.
4. **Any restart of RL needs a different reward.** Dr. GRPO on the 1.5B paid for list breadth and lost first-answer
   score (2.5 invalid slots per list vs 1.7). `GOAL.md` scores only the first answer.
5. **`gem_rank.py` caps distractors at 512; `GOAL.md` asks for up to 2,000.** All runs so far used 512, so they
   compare with each other. Don't change the cap partway through the gate.
6. **Dev sheets are small (median 925 answers).** On dev, 21 of 40 audited misses were real answers missing from the
   sheet, so read invention from audits, not miss rates.
7. **Uncommitted work sits in worktrees.** The `sft-high-scale` and `grpo-7b` idea notes were copied into this
   checkout on Dec 13, but their configs, data script and run scripts are still only in `.worktrees/`. A cleanup on Dec 13 already deleted uncommitted worktree files
   once.

## Gem results in one line

No model has produced the 100-point gem on clean held-out prompts at a usable rate. Before Dec 12, all runs
together had 2 gem guesses in 65,399. On dev, the untouched 7B with the gem prompt produced 3 gems in 2,688 draws
(`q7b_base_gem_dev84`, gem@1 0.11% [0, 0.33]). The only higher rate (`k62_hist84`, 0.86%) came from one prompt
that was in that adapter's training data.

## How this relates to other docs

- `GOAL.md` is the standing goal and rules. Only the human edits it.
- [`agents/krillion-game.md`](../krillion-game.md) holds the game's rules, tiers, matching and dataset facts.
  Plans link there instead of restating them.
- `agents/ideas/` holds per-idea experiment records, which the Codex runner and `CLAUDE.md` rules require.
  The docs here link to them and don't replace them.
- `RL_PLAN.md` and `RL_PLAN_Optimized.md` were replaced by [rl.md](rl.md) and [wiki-tool-agent.md](wiki-tool-agent.md)
  on Dec 13. The originals are in git at commit `c3c9092`. The Nov 30 plan in [`next_steps.md`](../next_steps.md)
  is covered in [rejection-sampling.md](rejection-sampling.md) and [base-models.md](base-models.md).
- `agents/research.md` (literature notes) and `agents/release.md` (packaging) are unchanged.

## Model and adapter names

| Name | What it is |
|---|---|
| 1.5B | `Qwen/Qwen2.5-1.5B-Instruct`, bf16 |
| 7B-4bit | `mlx-community/Qwen2.5-7B-Instruct-4bit`. Fine-tuning it with LoRA is QLoRA |
| `adapters/sft_all`, `sft_high` | 1.5B SFT on sheet answers ([sft.md](sft.md)) |
| `adapters/sft_rft`, `sft_rft_valbest`, `sft_rft_list` | 1.5B RFT, single-answer and list format ([rejection-sampling.md](rejection-sampling.md)) |
| `adapters/q7b4_rft_list`, `q7b4_rft_list_it100` | 7B list RFT; `it100` is the best model ([rejection-sampling.md](rejection-sampling.md)) |
| `adapters/m0_clean_pilot_01` | 7B clean control, trained without dev prompts ([rejection-sampling.md](rejection-sampling.md)) |
| `adapters/grpo_list`, `dr_grpo_list_v1` | 1.5B GRPO and Dr. GRPO ([rl.md](rl.md)) |
| `adapters/smoke_dpo_q7b_test` | 7B DPO smoke test ([preference-tuning.md](preference-tuning.md)) |
| `adapters/q15_sft_high_dev657`, `_it200` | 1.5B `sft_high` on the 657 dev-train prompts, steps 1,000 and 200 ([sft.md](sft.md)). `q7b4_sft_high_dev657` follows overnight |
