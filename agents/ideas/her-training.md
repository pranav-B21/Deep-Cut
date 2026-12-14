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
