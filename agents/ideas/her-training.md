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
