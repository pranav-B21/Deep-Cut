# Hindsight replay for first-answer selection

Dec 14, before generation. Follow the [selector plan](../plans/goal-conditioned-rl.md).
Select Qwen3-30B-A3B-Instruct-2507-4bit with dpo_q30b_gem_v1 because it had
the highest recorded gem recall and rank recall among the available clean
checkpoints. It has poor validity, so measure candidate coverage and validity
as well as reward. Check 32 draws per eligible train prompt before replay,
then hold the candidates fixed for all policies. The 10% test here is an
in-sample measure of training signal. The adapter trained on these prompts.

Test whether relabeling failed upper-tier attempts increases dev Deep Cut+
selection compared with ordinary replay. Use a one-step off-policy value
model on CPU. Predeclare a 50/50 replay mix, 300 updates, batch size 64,
seed 0. Main comparison uses 84 paired development prompts and 5,000 prompt
bootstrap resamples. Require a positive lower bound and validity loss at
most two percentage points to consider distillation. Keep test and val locked.

## Generator selection after the first train check

The 30B DPO generator fell two prompts short at 5/62. The remaining
held-out sampling run was already queued. Keep those draws separate.
Do not choose a generator based on scores on dev.

The fallback proposal is a supervised Qwen2.5-1.5B-Instruct LoRA. Its
241 training rows consist of the 98 designated training gems and 143
distinct Rare or Deep Cut first answers sampled by the frozen 30B on
the same training prompts. The monitoring set uses 32 other training
prompts. Train for a fixed 64 updates. This gives a generator the chance
to learn which types of answers to propose without filtering any of the
32 subsequent draws. Its recall on the training keys can reflect
memorization. Dev coverage is the check for generalization.

## Behavior and baselines

Each training episode requests a goal before a uniformly random action.
Shuffle the 32 slots without replacement and assign 8 valid, 8 Deep Cut+
and 16 gem requests. Log duplicate draw slots as separate episodes but
also count distinct prompt-answer successes. Use the same log in both
arms. Estimate binary terminal Q values with a shared 32-unit tanh layer
and three sigmoid heads, one per goal. The only inputs are proposal log
probability, answer repetition, word frequency, prompt overlap, text shape
and within-pool relative features. Score the selected action and goal alone.

Use fixed 32-slot dev pools. For the frozen comparison, ask the generator
to choose an option under each goal by greedy decoding restricted to the
32 option labels. Reload both selector checkpoints and pick their highest
valued option per goal. Evaluate the first pick using semi-strict and
strict matching. The primary seed is 0. As a sensitivity check repeat
initialization and replay sampling with seeds 1–4 on the same logged
actions, without choosing a winner by seed.

## Reproduce locally

Run in the HER worktree with the repository virtual environment active.
Use the existing raw snapshot and a local copy of the clean
`adapters/dpo_q30b_gem_v1`. Keep generated JSONL and weights local. Run
names below are for a fresh checkout. Existing results are never inputs
to a different train/dev split.

```bash
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1
python -m scripts.her_collect --name her_pool_smoke4 --limit 4
python -m scripts.her_train --pool her_pool_smoke4 --limit 4 --name her_fit_smoke4
python -m scripts.her_collect --name her_pool_train62
python -m scripts.her_collect --name her_pool_dev84 --split dev

# Fallback after the original train recall fell below 10%.
python -m scripts.her_warmstart
test ! -e adapters/her_proposal && mlx_lm.lora --config configs/lora.yaml \
  --data data/sft/her_proposal --adapter-path adapters/her_proposal \
  --iters 64 --batch-size 16 --learning-rate 0.00015 --val-batches 2 \
  --steps-per-report 8 --steps-per-eval 32 --save-every 32
python -m scripts.her_collect --proposal --limit 4 --name her_proposal_smoke4
python -m scripts.her_collect --proposal --name her_proposal_train62
```

The training command checks the generator's 32-draw recall before fitting
on all 62 prompts. The four-prompt run checks the training code only. The
model weights saved in `ordinary.npz` and `her.npz` are selector parameters,
including the training feature means and scales. Each set of weights
expects the same column order as `krillion.her.features`. The proposal LoRA
is separate from these value functions.

```bash
python -m scripts.her_train --pool her_proposal_smoke4 --limit 4 --name her_proposal_fit4
python -m scripts.her_train --pool her_proposal_train62 --name her_fit62
python -m scripts.her_collect --proposal --name her_proposal_dev84 --split dev
python -m scripts.her_eval --name her_dev84 --pool her_proposal_dev84 --fit her_fit62
```

## Fitting results

Both generators used 32 samples per prompt, temperature 0.7, top-p 0.95, seed
0 and at most 32 generated tokens. The frozen 30B DPO adapter supplied 14
gem draws on 5/62 prompts, two prompts short of the minimum. The full run
used the 1.5B supervised proposal after it reached 55/62 on train.
The 1.5B had seen all 98 training gems, so its training recall can reflect
memorization. Its monitoring loss dropped from 6.947 at initialization to
2.503 at step 32 and rose to 2.605 at the preselected final step 64.

The 1,984 draws contained 398 distinct normalized prompt-answer pairs,
with a median of five distinct options per prompt. Hindsight replay supplied
566 positive copies of failed actions. No copy changed the submitted text.
The new-pair column excludes prompt-answer pairs already counted as
successes under that goal in the original log.

| Goal | Original actions | Successes | Distinct successes | Replay copies | Distinct replay pairs | New pairs |
|---|---:|---:|---:|---:|---:|---:|
| Valid | 496 | 437 | 169 | 187 | 51 | 29 |
| Deep Cut+ | 496 | 390 | 126 | 379 | 89 | 31 |
| Gem | 992 | 371 | 72 | 0 | 0 | 0 |

Both selectors used 300 Adam updates with 64 samples, learning rate 0.003
and binary cross-entropy on terminal rewards. HER changes the training
class balance, so compare the selectors by paired dev outcomes, not loss.

## Held-out results, Dec 14, 2026

**Inconclusive.** With the Deep Cut goal, HER gained one qualifying first
answer and lost none relative to ordinary replay. The paired difference
was **+1.19 percentage points** (95% bootstrap CI 0.00 to +3.57).
Validity improved by 2.38 points (0.00 to +5.95). The lower bound for
Deep Cut+ had to exceed zero. We stopped before distillation.

Each selector saw the same 32 candidates for each of the 84 dev prompts.
Counts below use semi-strict matching and seed 0. Mean points include
zeros for misses. The last column counts distinct normalized first answers.

| Requested goal | Selector | Valid | Deep Cut+ | Gems | Mean points | Distinct answers |
|---|---|---:|---:|---:|---:|---:|
| Deep Cut+ | Frozen 1.5B | 14 | 2 | 0 | 5.71 | 81 |
| Deep Cut+ | Ordinary replay | 17 | 2 | 0 | 7.02 | 60 |
| Deep Cut+ | HER | 19 | 3 | 0 | 9.11 | 61 |
| Valid | Frozen 1.5B | 15 | 2 | 0 | 6.43 | 81 |
| Valid | Ordinary replay | 22 | 2 | 0 | 7.86 | 66 |
| Valid | HER | 24 | 3 | 0 | 9.82 | 65 |
| Gem | Frozen 1.5B | 14 | 2 | 0 | 5.71 | 81 |
| Gem | Ordinary replay | 19 | 3 | 0 | 8.39 | 75 |
| Gem | HER | 20 | 2 | 0 | 7.98 | 72 |

Changing the goal changed at least one choice on 61/84 prompts for HER,
58/84 for ordinary replay and 2/84 for the frozen model. Goal sensitivity
alone did not establish that the choices were better. With strict matching
the primary comparison stayed at 3 versus 2. With seeds 1 through 4 both
learned selectors scored 2/84 every time. These runs share the same episodes
and dev prompts, so they check training variability only.

### What limited performance

- **Candidate generation.** The 1.5B model produced at least one valid
  option on 65/84 prompts and a Deep Cut+ on 20/84. Only one of 2,688
  draws was a gem. Even perfect selection could reach only 1/84 on gems.
  The gap between train (55/62) and dev (1/84) suggests that the supervised
  generator memorized training answers. The splits differ in sheet size,
  so the gap alone cannot tell us how much it memorized.
- **Selection.** With the Deep Cut goal, HER chose a qualifying answer in
  3 of 20 possible cases (15%), compared with 2 of 20 (10%) for each
  baseline. The 566 hindsight copies added just 60 distinct successful
  pairs across goals. None added gem supervision under this relabeling rule.
- **Next step.** Measure how often a generator produces gems on prompts
  excluded from its supervised fit before investing in more replay. Use
  out-of-fold predictions on eligible training prompts to test that idea
  without touching validation or test.

This experiment trained a separate selector. The generator received
supervised LoRA updates only. The standalone player remains unchanged.
See the [training summary](../../results/her_fit62.summary.json) and
[dev results with confidence intervals](../../results/her_dev84.summary.json).
