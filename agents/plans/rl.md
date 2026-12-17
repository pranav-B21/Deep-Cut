# Reinforcement learning (GRPO, Dr. GRPO)

For each train prompt, sample a group of completions, score each against the answer sheet, and push the model
toward the above-average ones. The reward comes from offline sheet points, with no judge model. This doc replaces
`RL_PLAN.md` (Dec 1) and phases 0-1 of `RL_PLAN_Optimized.md` (Dec 4), which were deleted on Dec 13. Phases 2-5 of
the optimized plan are in [wiki-tool-agent.md](wiki-tool-agent.md). The originals are in git:
`git show c3c9092:agents/RL_PLAN.md` and `git show c3c9092:agents/RL_PLAN_Optimized.md`.

## Plan

### Original plan (`RL_PLAN.md`, Dec 1)

Goal: get a small model to name rare answers on prompts it has never seen, using past sheets as an automatic
reward. Train on older days, evaluate on recent ones.

List reward, shared by training and eval:

```text
guesses = dedupe(parse_final_list(completion))[:K]   # K = 3..5
reward  = sum(sheet points of guesses) / 100
        - λ * n_invalid - μ * n_duplicates + β * (any guess is krillion)
```

- Start with β = 0 until Deep Cut hits are reliable. Strict matching during training so the policy can't game
  fuzzy aliases.
- Curriculum: credit Deep Cut and Rare first, then add the Krillion bonus. Optionally down-weight giant sheets.
- Train on sheets of at most 500 answers early.

| Step | What | Success criterion |
|---|---|---|
| 0 | RFT warm start ([rejection-sampling.md](rejection-sampling.md)) | Game pts above obscure (27), valid at least 51% |
| 1 | List metrics in eval | Re-baseline base, obscure, SFT and RFT on one objective |
| 2 | Answer-time loop, no training ([base-models.md](base-models.md)) | Beat obscure on list metrics |
| 3 | List-reward GRPO, 0.5-1.5B, init from RFT | Better list max and Deep Cut rate, no spike in invention |
| 4 | `<think>` with the same reward | Better exploration without validity collapse |
| 5 | Search tools with a step penalty ([wiki-tool-agent.md](wiki-tool-agent.md)) | Krillion-in-list rate up |

Decisions recorded: offline sheet reward over preference models; a list objective over single first-valid;
RFT before GRPO; tools only after single-turn list GRPO works.

Target format for the later steps. The policy should learn when to stop searching, with a small cost per tool
step:

```text
<think>Obvious answers to avoid. Subcategories to try.</think>
<search>optional query</search>
<extract>optional facts from the result</extract>
<answer>
- candidate 1
- candidate 2
</answer>
```

| Risk | Mitigation |
|---|---|
| Krillion sparsity (about 1 per sheet; counts in [krillion-game.md](../krillion-game.md#the-gem-one-in-a-krillion)) | Shape the reward with Deep Cut, keep β small, report Krillion hits separately |
| Invention (the `sft_high` failure) | Invalid penalty, start from RFT, audit misses |
| Matcher gaming | Strict or semi-strict matching in training, hand audits |
| Sheet-size shift (train median 120, test 3,870) | Size-matched ablation. The 500-answer cap was later removed |
| Compute | Short reasoning first, sheet subsets, MLX LoRA |
| One-trick strategies (always one technical subtype) | Check held-out answer diversity |

### Fixes after the first run (`RL_PLAN_Optimized.md` phases 0-1, Dec 4)

The first GRPO run collapsed. The audit found six causes:

| # | Problem | Fix |
|---|---|---|
| 1 | Dividing by group std inflated tiny penalty differences in all-fail groups | Dr. GRPO: advantage = reward minus group mean, no std |
| 2 | Per-sequence length normalization favored short one-word answers | Normalize by a fixed token count |
| 3 | One prompt per update, one step per rollout (clipping never active), no KL, no gradient clipping | 8-16 prompts per step, KL to the warm start, gradient norm clip 1.0 |
| 4 | With a 0.2 invalid penalty, one safe common guess had higher expected reward than five risky rare ones | Convex reward: missing list slots pay the invalid penalty; score 0.7 x best slot + 0.3 x mean slot |
| 5 | Warm start never wrote lists; strict matching penalized plural and parenthetical variants | Start from list RFT; `semi_strict` matcher |
| 6 | The 500-answer sheet cap dropped the train sheets most like val and test (medians: train 120, val 2,443, test 3,870) | Remove the cap |

Also planned: outcome-based group filtering (skip groups where nothing is valid), uniqueness-aware advantage
reweighting (positive advantage times 1/f^α for an answer given f times in the group), and tracking PCMD (pairwise
correct-mode diversity) to catch collapse.

Convex reward for a single answer, as specified in the plan:

| Outcome | Reward |
|---|---|
| Invalid, not found in any tool output | -0.30 |
| Invalid, found in tool output (likely a missing alias) | -0.10 |
| Plankton (10) or Too Clever (15) | +0.10 |
| Schooler (30) | +0.30 |
| Rare (60) | +0.65 |
| Deep Cut (85) | +1.00 |
| Krillion (100) | +1.60, enabled once the valid Deep Cut rate passes 50% |

In list mode (K = 5) the reward is 0.7 x best slot + 0.3 x mean slot, missing slots pay the invalid penalty and
duplicates cost 0.15. Runs with tools add -0.03 per tool call beyond 2 turns.

Sources cited by the plan: Dr. GRPO, DAPO, phantom advantages
([arXiv:2609.13866](https://arxiv.org/html/2609.13866)), solution mode collapse and PCMD
([arXiv:2610.11064](https://arxiv.org/html/2610.11064v2)), uniqueness-aware RL
([arXiv:2601.08763](https://arxiv.org/html/2601.08763v2)).

### Current gate (`GOAL.md`, Dec 12)

RL only after `gem_recall@32` reaches 10% on train prompts, since RL can only amplify answers the model already
samples. Then use sheets with at least 1,000 answers, a gem bonus and a KL penalty to the warm start, and watch for
single-answer collapse. Idea record: [ideas/reward-training.md](../ideas/reward-training.md).

## How the training worked

The trainer is `scripts/grpo_train.py`. It continues training the warm-start RFT adapter's LoRA weights; the base
model stays frozen.

1. Rollout (`grpo_train.py:19`): pick a train prompt and sample a group of 8 list completions from the current
   model (list prompt, temp 1.0, top-p 0.95, up to 80 tokens), recording each token's log-probability.
2. Reward (`krillion/reward.py:52`): parse each list, match up to 5 guesses against the sheet, and score it.
3. Advantage (`krillion/rl.py:8`): reward minus the group's mean, so a list is pushed up only if it beat its
   siblings. GRPO also divides by the group's standard deviation; Dr. GRPO doesn't. Positive advantages are
   multiplied by 1/f^0.3, where f is how many lists in the group matched the same answers. Groups where nothing
   was valid, or every list had the same outcome, are skipped (`rl.py:30`).
4. Update (`grpo_train.py:68`): after 8 usable groups, take one AdamW step (lr 1e-5, gradient clip 1.0) on
   `−sum(advantage × clipped probability ratio) / length`, plus 0.02 × a KL estimate against the warm-start
   adapter. Dr. GRPO divides by a fixed 80 tokens; GRPO divides by each completion's own length, which made short
   replies cheap to reinforce.

Each batch of rollouts gets exactly one update (`--updates-per-batch 1`), so at update time the new and old
probabilities are equal, the ratio is 1, and the 0.8-1.28 clip never activates. In practice this is REINFORCE
with a group-mean baseline and a KL penalty.

The reward explains both runs. Convex mode (Dr. GRPO v1) scores each of 5 slots at its tier value (Plankton or
Too Clever 0.10, Schooler 0.30, Rare 0.65, Deep Cut 1.00, gem 1.60) or −0.2 if invalid or empty, then
`0.7 × best slot + 0.3 × mean slot − 0.15 per duplicate`. Linear mode (GRPO v1) is `sheet points / 100 − 0.2 per
invalid guess − duplicate penalty`.

| List | Convex (Dr. GRPO v1) | Linear (GRPO v1) |
|---|---|---|
| 1 Deep Cut + 4 invalid | 0.71 | 0.05 |
| 5 different Plankton answers | 0.10 | 0.50 |
| 1 Plankton, nothing else | 0.02 | 0.10 |
| 1 Rare + 4 invalid | 0.48 | −0.20 |

Under the linear reward a single safe guess beat a list with risky misses, and v1 collapsed to one common answer.
Under the convex reward one Deep Cut padded with invalid guesses beats a full list of safe answers, so Dr. GRPO v1
padded its lists: list max rose and first-answer game points fell. Neither reward cares which slot holds the best
answer.

## Experiments

### 1. Smoke test (Dec 1, Codex, entry 003)

6 train and 19 val examples, 2 RFT steps, 4 optimizer updates. `rl_plan_smoke_grpo_val` on 4 val prompts: list
max 8.75, list validity 37.5%. A pipeline check only.

### 2. GRPO v1: `adapters/grpo_list` (Dec 1-3, Codex, entry 004)

- 1.5B, initialized from `sft_rft_valbest` (single-answer RFT). 300 groups of 8 on train sheets capped at 500
  answers, Krillion bonus 0. 258 updates; 42 groups had tied rewards.

| Run | Split | List max | Single-guess completions | Deep Cut+ |
|---|---|---|---|---|
| `grpo_native_list_val` | val | +5.19 [3.08, 7.44] vs native-list RFT | 976 of 976 | 1.13% (base 2.25%) |
| `grpo_native_list_test` | test | 14.99 (RFT 12.98, base 13.23) | 2,047 of 2,048 | 1.51% |

- It collapsed to one common guess per completion (Kim Kardashian, Christmas, shovel). List validity rose from
  33% to 59% because common answers are valid. Training reward peaked near step 150 (0.17) and fell to 0.06.

### 3. Phase 0 cleanup (Dec 4, Cursor, entry 006)

Tightened multi-word fuzzy matching (rejects "Bubu Chicken" for "Hulu chicken"), added the `semi_strict` matcher,
and added PCMD, multi-answer rate and first-guess Deep Cut+ and Krillion metrics. Implemented the code fixes
from the table above, plus outcome filtering and uniqueness reweighting, in `krillion/rl.py`, `krillion/reward.py`
and `scripts/grpo_train.py`. Starting from a list warm start is a run choice, made in experiment 4.

### 4. Dr. GRPO v1: `adapters/dr_grpo_list_v1` (Dec 4, Cursor, entry 008)

- 1.5B, initialized from `sft_rft_list`. 300 prompt groups, 8 prompts per step, 37 optimizer updates, 4 groups
  skipped by the outcome filter. `semi_strict` matching, convex reward, no sheet cap.
- Full settings (`adapters/dr_grpo_list_v1/grpo_config.json`): group size 8, temp 1.0, 80 tokens, up to 5
  guesses, invalid penalty 0.2, duplicate penalty 0.15, Krillion bonus 0, uniqueness alpha 0.3, KL 0.02, clip
  0.8-1.28, gradient clip 1.0, lr 1e-5, seed 0.

| Val, 61 prompts | List max | Game pts (5) | Multi-answer | Deep Cut+ | Valid unique per list | PCMD |
|---|---|---|---|---|---|---|
| `rft_list_format_val` (warm start) | 32.2 [28.5, 35.8] | 36.2 [29.8, 43] | | 5.1% | 1.77 | |
| `q7b4_rft_list_it100_val` (7B, for reference) | 41.5 [36.5, 46.4] | 44.8 [37.5, 52.1] | 100% | 18.4% | 1.34 | 0.775 |
| `dr_grpo_list_v1_val` | 41.4 [37.2, 45.6] | 31.1 [24.8, 37.7] | 100% | 9.5% | 2.48 | 0.837 |

- List max rose to the 7B list RFT's level with no collapse (list sum 85.6 vs 55.5 for the warm start). Game
  points fell below the warm start because lists carried more invalid slots (2.5 vs 1.7).

## What we learned

- The first collapse had visible, fixable causes. With Dr. GRPO, the convex reward and a list warm start, the
  1.5B no longer collapsed.
- RL amplifies what the model already samples. Gems were almost never sampled (2 in 65,399 guesses before Dec 12),
  so RL can't find them yet. This is why `GOAL.md` gates RL on `gem_recall@32`.
- Small train sheets mark real rare answers as invalid (train sheets in July had a median of 58 answers), which
  punishes rarity and likely fed the v1 collapse. Use sheets with at least 1,000 answers for any "not on sheet"
  penalty.

## Before RL restarts: the gem signal

Checked against the code on Dec 13. `GOAL.md` item 6 sets the gate (gem_recall@32 ≥ 10% on train prompts), and
this doc and [ideas/reward-training.md](../ideas/reward-training.md) repeat it. The rest of this section isn't
written down anywhere else.

Nobody is working toward the gate. The Codex runner has been paused since 12:19 Dec 13. When unpaused, its brief
(`scripts/iteration_goal.md`) has it run the feasibility gate (item 2) and then stop for the human. RL comes after
items 3-5 (DPO, gem-weighted RFT, reasoning traces), which are the steps meant to raise gem recall.

| Gap | Detail | Needed before RL |
|---|---|---|
| The gate can't be measured | `dev_control.py` and `gem_rank.py` accept only `--split dev` or `val`. Nothing samples train prompts | A train-prompt option, and a definition of which prompts (the 62 dev-train sheets with ≥ 1,000 answers are the natural set) and which model (the RL warm start) |
| The 10% bar isn't derived | A prompt that just clears gem_recall@32 has a gem rate near 1 in 32 per sample. With groups of 8, that prompt puts a gem in a group 22% of the time. At exactly 10% recall, about 7 of 300 groups would contain a gem; groups of 32 raise that to about 19. Today's 7B (3 gems, all on 1 of 84 dev prompts) would give about 2 | Size the groups for the gem rate, or accept that RL at the gate mostly trains Deep Cuts |
| A gem pays little more than a Deep Cut | Convex reward: Deep Cut 1.00, gem 1.60. The plan above says 1.60 switches on once the Deep Cut rate passes 50%; the code applies it always. `--krillion-bonus`, added on top, was 0 in every run | Choose the bonus on dev (`GOAL.md`: "a controlled gem bonus") |
| The reward scores lists; the goal scores the first answer | 0.7 x best slot + 0.3 x mean slot, so a gem in slot 5 pays the same as in slot 1. Dr. GRPO v1 raised list max and lost first-answer game points | Reward the first answer, or weight slot 1 |
| Exact sheet match is the only gem indicator | One gem in a sheet of hundreds to thousands of answers, so the signal is binary and rare. No denser gem-likeness score exists | Optional: a training-time score applied only to on-sheet answers, such as the Stage 0 probe in [steering-vector.md](steering-vector.md) or a DPO adapter's implicit reward. Scoring only valid answers keeps it from paying for invention |
| The trainer's prompt set | `grpo_train.py` uses all 755 train prompts, including the 84 dev prompts, so an RL adapter would be contaminated on dev. It has a maximum sheet size (`--sheet-cap`) but no minimum | Train on dev-train only while iterating. Add a 1,000-answer minimum for the "not on sheet" penalty (`GOAL.md` data rule). That leaves 62 dev-train prompts with 98 gems, so 300 groups revisit each prompt about 5 times |

## Not yet run

- [Goal-conditioned RL with hindsight experience replay](goal-conditioned-rl.md) will test answer
  selection with a separate off-policy learner. The prior Wikipedia experiment used frozen weights.
- Dr. GRPO from the 7B list RFT (`q7b4_rft_list_it100`). Planned in entries 007, 008 and 010, never run. Set up
  Dec 13 on branch `grpo-7b` ([ideas/grpo-7b.md](../ideas/grpo-7b.md), `scripts/run_grpo_7b.sh`, the 1.5B run's
  exact settings) and put on hold by the human before it started: deferred to the runner under `GOAL.md`'s RL gate.
- Gem-bonus RL once `gem_recall@32` reaches 10% on train prompts.
- `<think>` plus RL (step 4 above).

## How to rerun

From the repository root with `.venv` active. Settings come from `adapters/*/grpo_config.json`.

```bash
# Dr. GRPO v1 (list RFT warm start; the other flags are the trainer defaults)
python -m scripts.grpo_train --rft-adapter adapters/sft_rft_list --output adapters/dr_grpo_list_v1 \
  --steps 300 --save-every 50
python -m scripts.evaluate --name dr_grpo_list_v1_val --style list --adapter adapters/dr_grpo_list_v1 --split val
```

Native list mode scores each completion on its own. Single-answer modes pool one list per prompt from the samples
and also report the older first-valid game score. The trainer and `evaluate.py` both accept `--krillion-bonus` and
`--scale-by-sheet-size`.

GRPO v1 ran on the trainer as of commit `b01a741`, before the Dr. GRPO changes, so today's `--algo grpo` doesn't
reproduce it. Its settings are in `adapters/grpo_list/grpo_config.json`: warm start `sft_rft_valbest`, 300 groups of
8, sheet cap 500, invalid penalty 0.2, duplicate penalty 0.1, Krillion bonus 0, lr 1e-5, seed 0. To rerun it, check
out `scripts/grpo_train.py`, `krillion/rl.py` and `krillion/reward.py` from `b01a741`.
