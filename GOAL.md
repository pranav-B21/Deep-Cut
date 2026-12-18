# GOAL.md: standing goal for autonomous agents

Read this file, `CLAUDE.md`, the last entries of `agents/logbook.md`, and `results/CHAMPION.json` at the start of every
iteration. Where this file and `CLAUDE.md` disagree, this file wins (see "Corrections" at the end).
Only the human edits this file. (2026-12-17: the target change below was written by Claude Code at the human's
explicit instruction, after Checkpoint 1 in `agents/next_steps.md`.)

## Objective

Fine-tune a **local open-weight model** so that, given a held-out Krillion prompt, **the single answer it submits is
a real Deep Cut or better (≥ 85 points)** as often as possible, without inventing answers or losing validity. Naming
the designated 100-point gem is the research stretch goal.

Why the change (Dec 17): a frontier model answering from memory gets gem@1 6.0% on dev, every local model ~0.1%, so a
5% gem target is a frontier-knowledge target; the gem is hand-picked for fun and worth only 15 points more than a Deep
Cut; and ~96% of accepted answers on held-out sheets are Deep Cuts (`agents/krillion-game.md`).

**Done** when, on the `test` split:
- `deepcut+@1` ≥ **20%**, with the paired CI against the M0 champion's test value excluding 0;
- `valid@1` no worse than the M0 champion's test value;
- invention rate on a 40-miss audit no worse than the M0 champion.

Stretch: `gem@1` ≥ 5% with a 95% bootstrap lower bound > 1% (the original target). For scale: across all runs before
Dec 12, 2 of 65,399 guesses were gems (0.003%). The agent may argue in the logbook that a target is wrong, but must
not change it.

## The deliverable

- A base model plus LoRA adapter (or merged weights), run with `mlx_lm` on this machine (Apple M4 Pro, 48 GB).
- Input: the prompt text. Output: one answer; the **first answer the model writes is the submission**. Up to 4 more
  may follow as retries, used only if earlier ones are invalid. That mirrors the game, where an invalid answer can
  be retried before the 25-second timer runs out.
- The model may reason in a `<think>` block. Including that, it must answer in **≤ 20 s per prompt**.
- At inference the model answers **alone**: no tools, retrieval, web, knowledge base, answer sheets, external models,
  separate rerankers, ensembles, or best-of-N selection.

## Metrics

All on the submitted (first) answer, matched with `SheetMatcher(mode="semi_strict")`, with 95% bootstrap CIs over prompts.
Paired bootstrap for comparisons.

| metric | definition | role |
|---|---|---|
| `deepcut+@1` | Submitted answer scores ≥ 85. Per prompt, estimated from 32 independent generations at the deployment decoding settings (the single greedy output if temperature is 0), then averaged over prompts. | **north star** |
| `gem@1` | P(submitted answer is a `krillion`-tier entry), estimated the same way. | stretch |
| `gem_rank` | Per prompt, score the gem(s) and up to 2,000 other sheet answers (fixed-seed sample) by the model's total log-probability of writing that exact string as its first answer, in the deployment format (thinking disabled). Report the median gem percentile, estimated recall@10 and @100 (percentile × sheet size), and MRR. Base models score at the level of a length-only ranker; use the length-banded `gem_rank_lm` (`scripts/gem_rank_lm.py`) with its shuffled-prompt control for gem-taste claims. | dev metric for the gem stretch |
| `gem_recall@32` | Share of prompts where any of the 32 generations is a gem. | shows whether the model can produce gems at all |
| `valid@1` | Submitted answer is on the sheet. | guardrail |
| `invented@1` | Miss rate × share of misses labeled `I`, from a 40-miss audit (labels in `CLAUDE.md`, `"labeler": "agent"`). | guardrail |
| `game_score` | Points of the first valid answer among the first 5 distinct answers, per prompt and per 7-prompt day. | secondary |

**Champion promotion** (on `val`): the candidate beats the champion on `deepcut+@1` with a paired CI excluding 0
(or on `gem@1`, if both are well above 0). Every guardrail must hold (point estimate at most 2 percentage points below the champion; invention no higher).
Record the champion in `results/CHAMPION.json` (adapter path, base model, decoding settings, run names, metrics, commit).

## Milestones

- **M0, instruments:** implement `gem@1`, `gem_rank` and `gem_recall@32`; create the dev split; start
  `results/LEDGER.jsonl` (one line per evaluation: run, split, metrics, date, commit). Measure the current champion,
  `adapters/q7b4_rft_list_it100` on `mlx-community/Qwen2.5-7B-Instruct-4bit`, on dev and val, then **once on test**.
  That test result is the baseline.
- **M1:** `deepcut+@1` ≥ 15% on val, guardrails holding (the M0 champion has 9.3%).
- **M2:** `deepcut+@1` ≥ 20% on val, guardrails holding.
- **M3 = Done** (above), confirmed on test.

Write a logbook entry and update `README.md`'s results table and `agents/next_steps.md` at each milestone.

## Data and evaluation protocol

- Splits (`data/splits.json`, do not modify): train Jul 16-Oct 31 (755 prompts), val Nov 1-10 (61 prompts, 62 gems),
  test Nov 11-30 (128 prompts, 137 gems).
- **Dev split for day-to-day iteration:** train days Oct 18-31, after dropping prompts whose sheet overlaps ≥ 50% with
  an earlier train sheet: 84 prompts, 101 gems, median sheet 925 answers. Save it as `data/dev.json`. Iterate by
  training on the other 657 train prompts and evaluating on dev. Before a val promotion, retrain the winning recipe on
  all of train and promote only if that model passes too.
- **Val is for promotion only.** Every val evaluation goes in the ledger. 61 prompts reused hundreds of times will be
  overfit, so don't use val to tune.
- **Test is locked.** Evaluate test only for the M0 baseline and to confirm an already-promoted champion meets a
  milestone, **at most once per 7 days**. Log each test run in `results/TEST_LEDGER.md` with its reason. Never use test
  to choose between candidates.
- **Gem labels are finite.** Editorial tiers exist only up to 2026-11-30. Rows from 2026-12-01 on
  (`source: popularity`) have tiers the dataset derived from player counts (~92% "krillion"). Never treat them as gem
  labels, never score gem metrics on them, and don't train on them, since they postdate test.
- **Early train sheets are partial:** median 58 answers in July, 69 in August, 255 in September, 589 in October.
  An answer missing from a small sheet is unknown, not invalid. Any reward or label that penalizes "not on the sheet"
  may only use sheets with ≥ 1,000 answers (104 train prompts, 148 gems). On smaller sheets, treat absence as 0.

## Allowed and not allowed

Allowed:
- Any open-weight base model that meets the inference budget, downloaded from Hugging Face.
- LoRA, QLoRA, DoRA or full fine-tuning; model merging.
- SFT, rejection-sampling fine-tuning and expert iteration, DPO/ORPO/KTO/SimPO, GRPO/Dr. GRPO, distillation from
  larger *local* open models, synthetic data, curricula, trained reasoning traces.
- At training time only: offline resources such as Wikipedia, `wordfreq` and the existing `WikiToolBox` to build
  or filter training data.

Not allowed:
- Anything at inference beyond the model itself.
- Paid or remote LLM APIs at any stage (ask the human first).
  Exception (human's decision, 2026-12-18): distillation from a frontier model at **training time** is allowed, e.g.
  frontier answers to train prompts, checked against train sheets, as fine-tuning data. The teacher never sees val
  or test prompts or any answer sheet. At inference the model still answers alone.
- Training on val or test sheets, or using test for any decision.
- Committing raw data, answer sheets or adapters; publishing anything derived from the dataset (its DATA-NOTICE.md).

## Operating rules (24/7 loop)

1. Pick the highest-value open hypothesis from the agenda below. Before running anything, write its hypothesis,
   expected effect and cost in the logbook.
2. Run the smallest experiment that could disprove it: `--limit 4` smoke test first, then dev.
3. Evaluate, append to the ledger, write the logbook entry (numbers, run names, conclusion; failures too), commit.
4. Promote if the rules pass. After 3 failed experiments in a row in one direction, write a short post-mortem and
   move to the next direction.

- **One GPU job at a time.** Other sessions use this machine. Before launching, check for running `mlx_lm`/Python
  model jobs and wait if one is running; concurrent jobs have caused Metal out-of-memory errors here.
- Every run gets a unique name. Never overwrite results or adapters. Each summary records the commit, config, seed
  and base model.
- Timebox training runs to 6 hours. Save checkpoints and choose among them by dev metrics, not validation loss alone
  (validation loss picked an overfit checkpoint before).
- Work on branch `codex/gem-goal` in small commits. Never push to `main`, force-push or rewrite history.
- If free disk drops below 40 GB, stop launching runs, log it and wait. Don't delete adapters or results.
- Within-noise results are reported as within noise, not as wins.
- **No more infrastructure work.** M0's dev and val numbers exist (`m0_*`, `k59`-`k64`, `q7b_base_gem_*`). Don't
  build harness, rehearsal, restart, transaction, recovery or verification tooling. Every session runs or analyzes
  a model experiment; change scripts only as far as the next model run needs, in the same session. The 40-miss
  invention exports for `k62_hist84` and `k63_hist61` were lost on Dec 13; regenerate the val one with existing
  tools when the M0 test baseline is run (test eligible after Dec 19 17:40 PT).

## Research agenda (priority order)

What earlier runs taught: fine-tuning on the model's **own valid answers** works (RFT gave the best model).
Plain SFT on sheet answers the model doesn't know teaches it to invent (`sft_high`: ~61% of guesses invented).
RL only amplifies what the model already samples, and the first GRPO run collapsed to one common guess. The gem is an
editor's pick of a satisfying, often funny, real answer (Chicken Poop skincare, Prancercise, Til Death Do Us Blart).
Surface features (word frequency, length, small embeddings) don't identify it. Knowledge and taste are the bottlenecks.

1. **M0 instruments** (above).
2. **Feasibility gate: do bigger base models know the gems?** Do this next. Items 3-6 wait for its result.
   Fine-tuning reorders what a model already knows; it doesn't add world knowledge from ~750 prompts. If no
   affordable base model produces or ranks the gem noticeably more often than the 7B, no recipe is likely to reach
   5% gem@1, and the target should be revisited before weeks go into DPO, RFT or RL.
   - **Baseline** (untouched `Qwen2.5-7B-Instruct-4bit`, dev, gem prompt, temp 0.7, 32 samples):
     `q7b_base_gem_dev84` gem_recall@32 1.2% [0, 3.6], gem@1 0.11%; `q7b_base_gem_rank84` median gem
     percentile 34.6% [19.3, 50.2], gem-rank recall@10 3.6%, recall@100 29.8%.
   - **Candidates:** untouched base models already in the local cache that meet the 20 s budget (measure latency
     first), e.g. `mlx-community/Qwen3-14B-4bit` and `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit`
     (thinking off; a thinking-on row only as a separate, timed run). Ask the human to download anything else.
   - **Method:** existing tools only (`dev_control.py`, `gem_rank.py`), the baseline's exact prompt, decoding,
     seed and sample count, all 84 dev prompts. Report gem_recall@32, gem@1, valid@1, Deep Cut+@1, gem rank
     (median percentile, recall@10, recall@100) and latency, with paired bootstrap CIs against the 7B.
   - **Pass:** some candidate reaches gem_recall@32 ≥ 5% or gem-rank recall@10 ≥ 15% on dev, with the paired
     CI against the 7B excluding 0. The best passing model becomes the base for items 3-5.
   - **Fail:** no candidate passes. Stop and ask the human (see below) with the table; don't start items 3-6.
   - One dev prompt is 1.2 points of recall; differences of one or two prompts are noise.
3. **Gem preference tuning:** DPO/ORPO pairs from train sheets: gem ≻ Deep Cut on the same sheet; Deep Cut ≻
   Plankton/Too Clever; the model's own valid answers ≻ its own invented answers (keeps validity).
4. **Rejection sampling toward gems:** sample many answers on train prompts and keep valid ones, weighted toward gems
   and Deep Cuts and toward what the tuned model rates as gem-like. Fine-tune so the *first* answer is the pick.
5. **In-model reasoning:** a short `<think>` (rule out common answers, brainstorm real quirky candidates, pick one),
   trained by rejection sampling on train prompts whose final answer was a Deep Cut or gem.
6. **RL** (`scripts/grpo_train.py`, Dr. GRPO): only after `gem_recall@32` ≥ 10% on train prompts. Use sheets with
   ≥ 1,000 answers, a gem bonus and a KL penalty to the warm start; watch for single-answer collapse and diversity loss.

Out of scope: tool or retrieval agents at inference (`agents/plans/tool-agent.md`) and the knowledge-base player
on branch `goal-learn-game`.

## Stop and ask the human when

- a milestone or the Done target is reached;
- the agenda item 2 feasibility gate has a result, pass or fail (report the table before starting item 3);
- you want to change a metric, target, split or data source, or use a paid API;
- disk is low, or the same blocker or failure has repeated 3 times;
- an action would delete or overwrite anything.

## Corrections to CLAUDE.md

- "Tiers come from how many players gave the answer" is wrong for the official data. Tiers are editorial, and each
  prompt has one designated gem chosen as a satisfying find, not the rarest answer. Player-count tiers appear only in
  the dataset's popularity rows from Dec 1, and they are not the game's tiers.
- The goal here is a single submitted answer. Earlier list metrics (`list_max`, `list_sum`) are secondary.
