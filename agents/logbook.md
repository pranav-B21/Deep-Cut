# Agent logbook

The [standing goal](../GOAL.md) is **at least 5% gem@1 on test** with a
95% bootstrap lower bound above 1%. Validity, Deep Cut rate and invention
rate must meet the M0 guardrails. The stretch target is 10%. Develop on
dev, reserve validation for M0 and promotion, and keep test locked under
the evaluation protocol.

## 2026-12-12 · Codex · Starting point

The [earlier 7B list adapter run](../results/q7b4_rft_list_it100_val.summary.json)
scored zero first-guess gem hits across 61 validation prompts. Sampled
first-guess validity was 49.5% and greedy validity was 63.9%. That run used
16 samples per prompt. M0 requires a fresh measurement under the standing
protocol. See [historical entries 013–015](../LOGBOOK.md) for the data audit
and runner setup.

### Research agenda

All six ideas are proposals. A linked experiment record will describe each
actual attempt, including its branch, worktree, evidence and decision.

| Priority | Idea | Decision |
| --- | --- | --- |
| 1 | [M0 instruments and gem rank](ideas/gem-rank.md) | Can we measure first-answer performance reliably? |
| 2 | [Compare model sizes](ideas/checkpoint-comparison.md) | Does a larger model retrieve more gems within 20 seconds? |
| 3 | [Gem preference training](ideas/gem-preferences.md) | Do same-prompt preferences improve first-guess hits? |
| 4 | [Rejection sampling](ideas/rejection-sampling.md) | Can the model learn to submit its own best answers first? |
| 5 | [Short reasoning traces](ideas/reasoning.md) | Does internal deliberation help within the time limit? |
| 6 | [Reward-based training](ideas/reward-training.md) | Is gem recall high enough to make reward feedback useful? |

## 2026-12-12 · Codex · Experiment records

Each new idea gets a separate local branch, worktree and Markdown record.
Before testing, record the hypothesis, expected effect, cost and method.
After every attempt, record evidence, uncertainty, failures, the decision
and the next step. The runner appends handoffs below in chronological order.
No pushes are allowed.

Offline tests verified two separate ideas, continuation in the same worktree,
interruption reporting and rejection of missing or overwritten notes. No
model experiment ran during setup. Next up is the M0 measurement harness.

## 2026-12-12 · Codex · M0 development split and release preparation

[Measurement plan](ideas/gem-rank.md) · local branch `codex/gem-goal`

**Hypothesis** Rebuilding the October holdout from the frozen training keys will give a separate development set for deciding which checkpoints deserve more work. The earlier adapter trained on the full train window, so its dev results cannot establish generalization.

**Expected effect** Reproduce 657 earlier training prompts and 84 dev prompts with 101 gems. Keep all 61 validation and 128 test prompts out of this check. This infrastructure work predicts no score gain.

**Cost** One CPU pass over the local archive, small synthetic tests and a local packaging check. No paid calls or locked evaluations.
