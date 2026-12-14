# Goal-conditioned reinforcement learning with hindsight experience replay

**Dec 14, 2026 · Training complete, result inconclusive.** On 84 dev prompts, the selector
trained with hindsight experience replay (HER) chose 3 Deep Cut+ answers versus 2 with ordinary
replay. The paired gain was 1.19 percentage points (95% CI 0.00 to 3.57). Four further seeds tied
at 2 each. Only one candidate set contained a gem. No method selected it. We stopped before
distillation and left the standalone player unchanged. See the [training report](../ideas/her-training.md)
and [paired results](../../results/her_dev84.summary.json).

The [Wikipedia exploration study](#goal-conditioned-wikipedia-exploration) motivated this experiment.
The selectors used model-generated candidates without Wikipedia.

With the Deep Cut goal, adaptive search found a qualifying title on 38 of 84 prompts. The model
submitted one of those titles on only 9. Holding the candidates fixed lets us test selection without
also changing what the search finds. Gem coverage is a separate problem. Only four prompts had a
designated gem anywhere in the cached page links.

## Selector experiment design

### Check the available training signal

Use the 657 training keys in `data/dev.json`, excluding dev, validation, test and dropped duplicates.
The [project rules](../../GOAL.md) restrict RL to sheets with at least 1,000 answers. A Dec 13 check
of the editorial sheets and the local `wiki_v4/evidence.jsonl` yielded these counts.

| Training data | Prompts | Deep Cut pairs | Gem pairs |
|---|---:|---:|---:|
| Eligible sheets | 62 | — | 98 |
| Saved 7B samples with at least one high-tier match | 38 | 89 | 1 |
| Wikipedia titles with at least one high-tier match | 12 | 1,181 | 4 |

Only 18 of the 62 eligible prompts have a manually mapped Wikipedia topic. The two sources can
overlap. These counts include all matched pairs before the export cap. Neither source records complete
goal-conditioned episodes, so neither is a replay buffer. Never train on the 84 dev traces.

First, measure `gem_recall@32` for a clean warm start with 32 independent first answers per eligible
training prompt, before any replay. Count a prompt once if any answer matches a designated gem.
Using these 62 prompts as the proposed denominator, the project’s 10% gate requires at least 7 hits on distinct prompts. The saved, filtered
7B examples cannot establish that rate. If the gate fails, report the shortfall and investigate
candidate generation before spending GPU time on RL. The existing model feasibility and promotion
rules still apply.

### Define the goal and reward

Record the prompt key, requested goal, ordered candidates, chosen action, submitted answer and
observed editorial tier. Score the first submission only. Keep sheet information out of the policy
input. Start with exact normalized sheet matches for training. Use the project’s semi-strict matcher
for dev and report exact matching as a sensitivity check.

| Requested goal | Reward 1 when the first submission is… | Reward for an 85-point answer |
|---|---|---:|
| Valid | Any accepted answer | 1 |
| Deep Cut+ | A Deep Cut or a gem | 1 |
| Gem | The designated 100-point answer | 0 |

A scored failure earns 0. Keep every original transition. For a failed goal with a verified lower
achievement, add one copy with the highest goal the submission actually met and recompute its reward.
An attempt at a gem that earns 85 stays a failed gem attempt and also becomes a successful Deep Cut+
example. A 60-point answer can be replayed as valid. An unmatched answer supplies no positive copy.
Never label an unselected title as an achievement or infer a gem from word rarity.

### Isolate the effect of replay

1. **Collect fresh training episodes.** Start with four eligible prompts to check action logging,
   rewards and split isolation. Freeze the candidate generator, candidate order and random seeds.
   Use model-generated candidates across all eligible prompts. Track a separate Wikipedia-assisted
   training condition only on matched prompts. Do not select candidates using sheet labels.
2. **Train a goal-conditioned answer selector.** Treat each choice as a one-step episode. A small
   off-policy value model scores a candidate given the prompt, candidate set and goal. Fit the score
   for the selected action to its terminal binary reward. Keep exploration and logged actions the
   same across the two training runs. The selector is a research diagnostic only.
3. **Compare ordinary replay with HER.** Use the same initialization, source episodes, number of
   updates and batch size. In the HER arm start with half original and half relabeled samples.
   In the control fill the same slots by resampling original transitions. Log unique successes by
   goal separately from duplicates. Compare both with the frozen model choosing from the same sets.
4. **Measure transfer.** If selection improves, use verified training choices to fine-tune a
   standalone student. Compare against a student trained on the same number of original examples.
   Evaluate the student with the prompt alone, without Wikipedia, external selection or retries
   before the first submission.

[Andrychowicz et al.](https://arxiv.org/abs/1707.01495) describe HER for off-policy RL. The existing
[Dr. GRPO trainer](../../scripts/grpo_train.py) uses token probabilities recorded under the original
prompt. Changing the requested goal changes that prompt. Feeding relabeled trajectories directly into
the current policy-ratio loss would use the wrong probabilities. Keep the first replay experiment
separate from [the GRPO plan](rl.md). Fine-tuning the student on verified answers is supervised
distillation, a separate step.

### Decide whether to continue

On the same 84 dev prompts, compare HER with ordinary replay under the Deep Cut goal. The primary
diagnostic is the paired difference in Deep Cut+ first-answer rate across **all** prompts. Also report
the fraction of candidate sets containing a qualifying answer, the fraction of those sets where the
model chose one, and how often changing the goal changes its choice. Use 5,000 paired bootstrap
resamples over prompts. Report validity, gem hits, mean points and diversity by goal.

Advance to distillation only if the 95% interval for the primary difference is above zero and validity
drops by at most two percentage points. If the interval spans zero, report the result as inconclusive.
If few sets contain gems, report the coverage limit separately. More Deep Cuts alone cannot establish
better gem selection. Only a standalone student can qualify for promotion under `GOAL.md`.

## Goal-conditioned Wikipedia exploration

**Dec 13, 2026.** Adaptive search surfaced a Deep Cut or better on **38 of 84 prompts**, compared with
**29 of 84** for fixed search. The model rarely selected those titles. We found no clear improvement in
first-answer scores over fixed search.

We evaluated the frozen `Qwen2.5-7B-Instruct-4bit` without an adapter on the same 84 development prompts
under three goals. The model received no scores or sheet entries while answering. We used greedy decoding
and made no weight updates. This was a separate inference experiment. The standalone player is unchanged.

- **Direct** gave the model the question and goal alone.
- **Fixed** added up to 20 randomly sampled titles from the cached links of a manually assigned Wikipedia page.
- **Adaptive** showed the same first eight titles, then asked the model to choose familiar, uncommon or very
  obscure words for the next 12 titles. We used English word frequency as a proxy for familiarity. This
  took one additional model call with the same title budget. The model could still answer from memory.

### First-answer results

Each row covers 84 prompts. All 756 responses were nonempty. **No condition produced a 100-point gem.**
The project’s semi-strict matcher scored the first answer. The [Dec 4 Wikipedia experiment](wiki-tool-agent.md) scored the best of
up to five answers on a different split, so its 39.7 mean is not directly comparable.

| Goal | Search | Valid | Deep Cut+ (85 or 100) | Mean points |
|---|---|---:|---:|---:|
| Valid | Direct | 53 (63.1%) | 0 (0.0%) | 11.1 |
| Valid | Fixed | 47 (56.0%) | 5 (6.0%) | 17.8 |
| Valid | Adaptive | 49 (58.3%) | 6 (7.1%) | 17.9 |
| Deep Cut | Direct | 46 (54.8%) | 3 (3.6%) | 17.6 |
| Deep Cut | Fixed | 52 (61.9%) | 12 (14.3%) | 30.1 |
| Deep Cut | Adaptive | 49 (58.3%) | 10 (11.9%) | 26.3 |
| Krillion gem | Direct | 35 (41.7%) | 3 (3.6%) | 15.8 |
| Krillion gem | Fixed | 40 (47.6%) | 10 (11.9%) | 24.4 |
| Krillion gem | Adaptive | 38 (45.2%) | 9 (10.7%) | 21.1 |

The primary comparison was Deep Cut+ rate under the Deep Cut goal. Adaptive search gained four hits and
lost six relative to fixed search, a difference of **−2.4 percentage points** (paired 95% bootstrap CI
−9.5 to +4.8). The ranking reversed under exact normalized matching, with 9 adaptive hits versus 8 fixed.
Neither scoring rule established a winner.

### How the goal changed exploration

Changing the goal changed the search action on 79 of 84 prompts and the final answer on 73. We also
repeated the planning step with the first eight titles hidden, keeping the question and goal fixed.
The last column counts decisions that changed when the model could see those titles.

| Goal | Familiar | Uncommon | Very obscure | Fixed fallback | Changed with titles visible |
|---|---:|---:|---:|---:|---:|
| Valid | 11 | 66 | 6 | 1 | 19/83 |
| Deep Cut | 0 | 41 | 43 | 0 | 31/84 |
| Krillion gem | 0 | 3 | 81 | 0 | 3/84 |

One malformed action fell back to fixed search and was excluded from the paired planning check.
The gem goal led the model to choose the most obscure band almost regardless of the initial evidence.
Only four prompts had an exact gem anywhere in the cached page links, and only one had a gem in the titles
reachable through the three search actions.

Under the Deep Cut goal, the model submitted an exact qualifying title on 9 of the 38 prompts where
adaptive search supplied one, versus 8 of 29 for fixed search. This motivated [holding the candidate list constant](#selector-experiment-design)
in the replay comparison.

The full report and data are on branch `codex/wiki-goals` at `ee2def2`. The four-prompt pilot
(`wiki_goals_pilot4`) overlaps the full run and adds no independent observations.

```bash
git show ee2def2:agents/ideas/wiki-goals.md
git show ee2def2:results/wiki_goals_q7b_dev84.summary.json
git show ee2def2:results/wiki_goals_q7b_dev84.diagnostics.json
```
