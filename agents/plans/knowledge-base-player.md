# Knowledge-base player (branch `goal-learn-game`)

A player that combines the 7B list RFT's sampled candidates with a knowledge base built from past days' sheets,
then picks which answers to submit. Out of scope under `GOAL.md` because it uses scaffolding at inference. The code
(`krillion/knowledge.py`, `krillion/player.py`, `scripts/replay.py`, `scripts/kb_check.py`,
`scripts/update_data.py`) exists only on branch `goal-learn-game` (also on origin), not on `rl-plan-optimized`.
The full plan is `agents/LEARNING_PLAN.md` on that branch.

## Plan (Dec 7, Claude Code, entry 011 on that branch)

Reframe the project from "one-shot a Krillion" to learning the game day by day:
1. A knowledge base built only from days before the one being played.
2. A walk-forward replay that plays each day with what was known the day before.
3. An on-demand player for a set of prompts.
4. Later: periodic retraining of the 7B on new days, and a daily data check.

## Experiments

### 1. How well do past sheets predict later ones? (Dec 7, entry 011)

Nov 1-30 prompts against all earlier days, read-only:
- Spearman correlation between an answer's old and new tier: 0.38 across any prompt, 0.52 within the same
  category, 0.66 on a related prompt (at least 5% answer overlap).
- 83% of later Plankton answers had been seen before, against 9% of Deep Cut answers.
- 62 of 189 held-out prompts have a related earlier prompt.

### 2. Knowledge base and knowledge check (Dec 12, entry 012)

`KnowledgeBase`: answer memory per category and per prompt, TF-IDF prompt retrieval, and a tier calibration
learned by replaying the last 30 days.

| History (`kb_val_*`, val days) | Coverage | Plankton answers seen before | Spearman (seen answers) | Plankton flagged at 35 pts or less |
|---|---|---|---|---|
| 30 days | 17% | 81% | 0.35 | 1% |
| 60 days | 22% | 86% | 0.37 | 8% |
| all | 23% | 90% | 0.40-0.42 | 19% |

More history helped on every metric. Text retrieval of related prompts was weak (precision 0.15-0.35).

This entry also found the Dec 1 data change: rows from Dec 1 are `source: popularity`, with tiers the dataset
derives from player counts, not the game's editorial tiers (see `GOAL.md`, "Gem labels are finite", and [krillion-game.md](../krillion-game.md#the-dataset-we-use)).

### 3. Learning player and walk-forward replay (Dec 12, entry 013)

Candidates come from 16 sampled lists of `q7b4_rft_list_it100`. The player picks the K attempts with the highest
expected first-accepted score, using an outcome model learned from its own revealed guesses.

Test, Nov 11-30, 140 prompts (`replay_test_v2`, knowledge frozen at Nov 11), points per prompt:

| K | Model order | Consensus | KB frozen | KB growing | Oracle |
|---|---|---|---|---|---|
| 1 | 23.6 | 28.0 | 29.9 | 28.8 | 75.7 |
| 3 | 39.9 | 35.9 | 42.0 | 42.1 | 75.7 |
| 5 | 44.7 | 38.0 | 49.8 | 47.7 | 75.7 |

- KB minus model order: +5.2 [-0.9, 11.3] at K=1, +3.0 [-2.8, 8.9] at K=5. Not significant.
- KB minus consensus: +9.7 [5.1, 14.4] at K=5.
- Growing minus frozen knowledge: all CIs include 0.
- On val (70 prompts, used for design) KB minus model was +13 to +17 at every K. On December popularity data
  (secondary, derived tiers) it was +14.1 [4.6, 23.2] at K=1.

## What we learned

- The knowledge base reliably beats picking the most-agreed answers, and beat the model's own order on val and
  December, but only by about 3 points, within noise, on test.
- No sign of getting better day by day over 10-20 days. The knowledge check shows gains from 30 to 108 days of
  history, so the effect is slow.
- The largest gap is ranking within the candidate pool: the oracle scores 530 of 700 points per day vs 334.

## Side effect for current work

`replay_test_v2` ran on the test split on Dec 12 at 17:40 PT. The Codex preflight counts it as a test use, so
under the one-test-per-7-days rule test is locked until after Dec 19, 17:40 PT.

## Not run

A learned ranker over the candidate pool, and periodic retraining of the 7B on new days.
