# Plans and experiments by training type

As of 2026-12-17. Each doc covers one kind of training or model work: the plan, every experiment run with
run names and numbers, what we learned, and what comes next. The sections below group the docs by status. A doc
appears twice when part of it is finished and part isn't. The current plan (waves, checkpoints, dates) is in
[`next_steps.md`](../next_steps.md).

The sources are `agents/logbook.md` (entries 001-015, then dated entries from Dec 12), the Codex
experiment record `agents/ideas/20261212-195931-e8b05968.md`, the `goal-learn-game` branch logbook (entries
011-013), the logbooks and idea notes on the `codex/her-training`, `codex/wiki-goals` and `codex/wiki-training`
branches, the idea notes in the `sft-high-scale`, `grpo-7b` and `rft-clean657` worktrees, `results/LEDGER.jsonl` and
the committed `results/*.summary.json` files.

Scorer caveat: until Dec 17, `scripts/evaluate.py` scored first answers with fuzzy matching whatever `--match-mode`
said, while `scripts/dev_control.py` uses `semi_strict`. Numbers from the two scripts don't compare directly (see
[krillion-game.md](../krillion-game.md#matching-aliases-and-autocorrect)).

## In progress

| Track | Doc | What's running | When |
|---|---|---|---|
| Does a bigger model invent less after `sft_high`? (`sft-high-scale`) | [sft.md](sft.md) | All six dev runs done Dec 14. Valid: 1.5B 44.9% → 8.5%, 7B 61.2% → 15.3% (`evaluate.py`, so first answers scored fuzzy; 7B `sft_high` is 12.6% under `semi_strict`). Game pts: 7B 18.5 → 34.3, 1.5B unchanged | Hand-labeled invention audit with Wikipedia checks in progress, then the decision rule |
| Clean full-size 7B list RFT control, `rft_clean657` | [rejection-sampling.md](rejection-sampling.md) | The champion's recipe trained only on the 657 dev-train prompts (worktree `.worktrees/rft-clean657`) | Training started Dec 17. Every Wave 2 candidate in [`next_steps.md`](../next_steps.md) is compared against it |

## Pending: planned, waiting on a gate or a date

| Track | Doc | Waiting on | State |
|---|---|---|---|
| M0 test baseline of `q7b4_rft_list_it100` | [evaluation.md](evaluation.md) | Test lock, until after Dec 19, 17:40 PT | Dev and val numbers exist. Regenerate the lost val 40-miss invention export in the same run |
| Deep-Cut-first RFT (was gem-weighted RFT, `GOAL.md` item 4) | [rejection-sampling.md](rejection-sampling.md) | The `rft_clean657` control and the human's review (Checkpoint 1) | Wave 2. Built from the control's own samples, weighted to Sep+ sheets |
| DPO, own valid over own invented | [preference-tuning.md](preference-tuning.md) | Control and Checkpoint 1 | Wave 2. Pairs not built yet. "Invented" = absent from a sheet with ≥ 1,000 answers and not on Wikipedia |
| Wikipedia-augmented training data (`codex/wiki-training`) | `agents/ideas/wiki-training.md` on that branch | Control and Checkpoint 1 | Built, never trained: 879 augmented rows vs a 561-row control set; 177 of 218 mapped train prompts gained a verified high-tier answer. Wave 2 rebases it onto the control's samples |
| Pick the best answer: brainstorm, check, choose, recover from a miss | [pick-best-answer.md](pick-best-answer.md) | Pieces 1 and 2 (dev measurement, signal study) | Master plan, Dec 25, at the human's request. Extends reasoning traces |
| Reasoning traces (`GOAL.md` item 5) | [reasoning-traces.md](reasoning-traces.md) | The human (the feasibility gate failed) | New plan, Dec 13. Idea note: [ideas/reasoning.md](../ideas/reasoning.md) |

## Paused or stopped

| Track | Doc | Why it stopped | What restarts it |
|---|---|---|---|
| Fine-tuning a model bigger than 7B | [bigger-models.md](bigger-models.md) | Needed the feasibility gate to pass; it failed | Listed under "Later" (adding knowledge) in [`next_steps.md`](../next_steps.md) |
| RL (GRPO, Dr. GRPO), `GOAL.md` item 6 | [rl.md](rl.md) | `GOAL.md` defers RL until the model samples gems. Dr. GRPO on the 7B was set up on Dec 13 (`grpo-7b` worktree) and deferred to the runner without running | gem_recall@32 ≥ 10% on train prompts, or a first-answer reward per [`next_steps.md`](../next_steps.md) "Later". See "Before RL restarts" in [rl.md](rl.md) |
| Codex 24/7 runner | [evaluation.md](evaluation.md) | Manually paused at 12:19 Dec 13. Its last five sessions built restart, recovery and ledger tooling, which `GOAL.md` now forbids | The human unpauses it |
| Tool and retrieval agent | [wiki-tool-agent.md](wiki-tool-agent.md) | Out of scope: `GOAL.md` allows no tools at inference | Only a change to `GOAL.md` |
| Knowledge-base player | [knowledge-base-player.md](knowledge-base-player.md) | Out of scope: scaffolding at inference. +3.0 [-2.8, 8.9] on test, within noise | Only a change to `GOAL.md` |

## Done exploring

| Track | Doc | Outcome |
|---|---|---|
| Feasibility gate: do bigger untouched models know the gems? (`GOAL.md` item 2) | [base-models.md](base-models.md) | Failed. Dev, gem prompt: Qwen3-14B gem_recall@32 0/84, gem-rank recall@10 2.4%, median gem percentile 32.7%; Qwen3-30B-A3B 1/84, 3.6%, 26.3%; 7B baseline 1/84, 3.6%, 34.6%. The bar was 5% recall or 15% rank recall@10. The metric itself is suspected to measure string length: ranking by "shorter is likelier" gives a 34.8% median percentile (logbook, Dec 14) |
| 30B DPO toward gems, `dpo_q30b_gem_v1` | [preference-tuning.md](preference-tuning.md) | Validity collapsed: valid@1 42.4% → 15.8% against untouched Qwen3-30B-A3B (`q30b_base_gem_dev84`). Deep Cut+@1 3.2% → 9.1%, gem@1 0.15%, gem on 2/84 prompts. Gem-rank recall@10 rose to 16.7%, on the metric suspected above. The adapter trained the expert router, not the experts |
| Goal-conditioned RL with hindsight replay (HER), `codex/her-training` | [goal-conditioned-rl.md](goal-conditioned-rl.md) | Inconclusive. Selectors on fixed 32-answer dev pools, Deep Cut goal: HER 3/84 Deep Cut+, ordinary replay 2/84, frozen generator 2/84; HER +1.19 points, paired CI [0.00, 3.57]; other seeds tied. Only 20/84 pools held a Deep Cut+. No gems |
| Goal-conditioned Wikipedia search, 7B, `codex/wiki-goals` | [goal-conditioned-rl.md](goal-conditioned-rl.md#goal-conditioned-wikipedia-exploration) | Inconclusive. Under the Deep Cut goal, adaptive search found qualifying titles on 38/84 dev prompts versus 29/84 for fixed search. First-answer hits were 10 versus 12 (−2.4 points, paired CI −9.5 to +4.8). No gem hits |
| Krillion rules reference, `agents/krillion-game.md` | [krillion-game.md](../krillion-game.md) | Done Dec 17. One doc for the game's rules, tiers, matching and dataset facts, each labeled by source. Other docs link to it |
| Plain SFT on sheet answers, 1.5B (`sft_all`, `sft_high`) | [sft.md](sft.md) | Negative. Validity fell from 51% to 13% and about 61% of guesses were invented |
| Base models and prompts, 1.5B and 7B | [base-models.md](base-models.md) | Baselines set. The 7B knows more; the obscure prompt trades validity for rarity; the gem sits near the 35th percentile of its sheet |
| Answer-time ranking by low log-probability | [base-models.md](base-models.md) | Negative: list sum -12.46 [-24.34, -0.25]. It picks invented strings as often as rare real ones |
| RFT on the 1.5B (plain, list) and 7B (list) | [rejection-sampling.md](rejection-sampling.md) | Best recipe. `q7b4_rft_list_it100`: 44.8 game pts on val, 0 gems on dev prompts it never saw |
| Clean 7B control, `m0_clean_pilot_01` | [rejection-sampling.md](rejection-sampling.md) | No change from base on any metric. 16 updates was too few |
| GRPO v1 and Dr. GRPO v1, 1.5B | [rl.md](rl.md) | v1 collapsed to one common guess. Dr. GRPO raised list max to 41.4 but game pts fell from 36.2 to 31.1 |
| Shallow-feature gem probe | [evaluation.md](evaluation.md) | Negative: the gem ranked first for 0 of 61 val prompts |
| M0 instruments: dev split, first-answer metrics, gem rank, ledger, latency, contamination audit | [evaluation.md](evaluation.md) | Done apart from the test baseline above |
| Frontier ceiling, `ceiling_frontier_dev84` | [logbook, Dec 14](../logbook.md) | A frontier model answering from memory, no tools: valid 91.7%, Deep Cut+ 36.9%, gems 5/84 (6.0%). Every 7B run: gem@1 about 0.1% |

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

1. **The clean full-size 7B RFT control is training now** (`rft_clean657`). Every adapter trained on all of train is
   contaminated on dev (36 of the 84 dev prompts were in the champion's training data), and the clean pilot had
   only 16 updates. All Wave 2 candidates compare against this control.
2. **The champion has never been run on test.** Its best numbers are on val, with a checkpoint picked on val loss.
3. **Two invention-label files were lost on Dec 13** (`k62_hist84`, `k63_hist61`), so the 6.4% val invention figure
   has no saved labels behind it until the test baseline regenerates them.
4. **Any restart of RL needs a different reward.** Dr. GRPO on the 1.5B paid for list breadth and lost first-answer
   score (2.5 invalid slots per list vs 1.7). `GOAL.md` scores only the first answer.
5. **Gem rank may only measure string length.** A "shorter is likelier" ranker matches the 7B's median gem
   percentile on dev (34.8% vs 34.6%). A Wave 1 check compares each model's gem rank against that baseline. Separately,
   `gem_rank.py` caps distractors at 512 while `GOAL.md` asks for up to 2,000; all runs used 512.
6. **Dev sheets are small (median 925 answers).** On dev, 21 of 40 audited misses were real answers missing from the
   sheet, so read invention from audits, not miss rates.
7. **Work sits on unmerged branches.** HER (`codex/her-training`), Wikipedia goals (`codex/wiki-goals`), the wiki
   training data (`codex/wiki-training`), `sft-high-scale` and `grpo-7b` are committed on their branches but not merged
   here. `sft-high-scale` also changes `scripts/evaluate.py` (adds `--split dev`).
8. **`scripts/evaluate.py` scored first answers fuzzy until Dec 17,** whatever `--match-mode` said. It now honors an
   explicit `--match-mode` everywhere; with no flag it keeps the old mix (first answers fuzzy, lists strict) so old
   runs reproduce. Pass `--match-mode semi_strict` for `GOAL.md` metrics.

## Gem results in one line

No model has produced the 100-point gem on clean held-out prompts at a usable rate. Before Dec 12, all runs
together had 2 gem guesses in 65,399. On dev, the untouched 7B with the gem prompt produced 3 gems in 2,688 draws
(`q7b_base_gem_dev84`, gem@1 0.11% [0, 0.33]). The only higher rate (`k62_hist84`, 0.86%) came from one prompt
that was in that adapter's training data. The 30B DPO run reached gem@1 0.15% with gems on 2 of 84 dev prompts. A
frontier model answering from memory got 5 of 84 (`ceiling_frontier_dev84`).

## How this relates to other docs

- `GOAL.md` is the standing goal and rules. Only the human edits it.
- [`agents/krillion-game.md`](../krillion-game.md) holds the game's rules, tiers, matching and dataset facts.
  Plans link there instead of restating them.
- `agents/ideas/` holds per-idea experiment records, which the Codex runner and `CLAUDE.md` rules require.
  The docs here link to them and don't replace them.
- `RL_PLAN.md` and `RL_PLAN_Optimized.md` were replaced by [rl.md](rl.md) and [wiki-tool-agent.md](wiki-tool-agent.md)
  on Dec 13. The originals are in git at commit `c3c9092`. The Nov 30 plan
  that used to be in [`next_steps.md`](../next_steps.md) is covered in [rejection-sampling.md](rejection-sampling.md)
  and [base-models.md](base-models.md); `next_steps.md` now holds the Dec 17 plan.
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
| `adapters/q15_sft_high_dev657`, `_it200` | 1.5B `sft_high` on the 657 dev-train prompts, steps 1,000 and 200 ([sft.md](sft.md)) |
| `adapters/q7b4_sft_high_dev657` | 7B `sft_high` on the 657 dev-train prompts ([sft.md](sft.md)) |
| `adapters/dpo_q30b_gem_v1` | Qwen3-30B-A3B DPO toward gems, trained without dev prompts ([preference-tuning.md](preference-tuning.md)) |
| `rft_clean657` | 7B list RFT on the 657 dev-train prompts, the Wave 2 control (training Dec 17) |
