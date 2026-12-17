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
protocol. See [historical entries 013–015](logbook_earlier.md) for the data audit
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

### Check the baseline training labels before choosing the next recipe

**Hypothesis** Earlier rejection sampling may have produced high-tier lists with few or no editorial gem examples, and may have included prompts now reserved for dev.

**Expected effect** Estimate how much direct gem supervision the adapter received and identify overlap. Use this to choose a clean comparison, never as held-out performance.

**Cost** One CPU pass over earlier training rows and the frozen archive. Report aggregate counts only.

**Evidence** The partition exactly reproduced 657 train, 84 dev, 14 excluded and 101 dev gems. The historical training file contained 382 distinct lists with 1,270 guesses. Normalized exact matching found 36 gems, 35 in first position. Of 382 training prompts, 36 are now in dev and seven were excluded. The filtered file has 339 examples, including 32 first-position gem matches. No val or test evaluation was run.

**Decision** Keep the historical adapter for M0 reporting. Train a separate control from the untouched base before selecting any new recipe on dev. The local preview produced nonempty answers to four synthetic prompts in 0.646–1.000 seconds each after load. This is only a packaging check.

### Clean control · codex/gem-goal

**Hypothesis** A short list-format LoRA warmup can improve valid first answers on disjoint dev prompts. The earlier contaminated adapter cannot serve as the control for this comparison.

**Expected effect** Better first-answer validity than the base at identical greedy settings. Treat results on four prompts only as pipeline checks. Do not promote from a pilot.

**Cost** Offline, one Metal job at a time. Four-example training smoke first, then a small 16-step pilot on the 339 clean examples. Budget a few minutes and under 1 GiB of adapter artifacts. No val or test access.

### 2026-12-12 · Clean control results · codex/gem-goal

[Training research](research.md) · [Release checklist](release.md) · [M0 plan](ideas/gem-rank.md)

**Evidence** In `.worktrees/gem-goal`, a four-example smoke fit passed. Trained
`adapters/m0_clean_pilot_01` from the 4-bit Qwen2.5 7B base with the filtered
339-example pool, 8 LoRA layers, rank 16, seed 0, batch 4, 16 updates,
learning rate 0.00005. Kept checkpoints 8 and 16. Greedy list generation
scored only the first answer, using semi-strict matching. Four-prompt checks
`m0_base4` and `m0_pilot4` preceded the full dev comparison.

| Dev run | Valid first | Deep Cut or better | Gem first |
| --- | ---: | ---: | ---: |
| m0_base_dev84 | 39/84 | 7/84 | 0/84 |
| m0_pilot_dev84 | 41/84 | 3/84 | 0/84 |

Paired 95% bootstrap intervals for pilot minus base were −8.3 to +13.1
percentage points for validity and −10.7 to 0 for Deep Cut or better.
The pilot did not establish an improvement. No validation or test access.
Run summaries and the evaluation ledger live under the worktree's results/.

**Decision** refine

**Next** Keep this checkpoint as a control. Complete the gem-rank probe and
32-sample dev recall measurement before choosing between increasing model
knowledge and training better first-answer selection. Do not promote.
The runner remains uninstalled pending authorization.

## 2026-12-12T19:59:32-08:00 · Started · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

New experiment worktree created.

### 2026-12-12 · Service activation verified

After authorization, the per-user launch agent started at 19:59 Pacific on AC power. The first headless Codex session opened its own worktree, read the project instructions and began inspecting the M0 artifacts. The hourly schedule is active. Each session may use two research or review subagents and one primary GPU worker. No public release or Git push.

## 2026-12-12T20:27:23-08:00 · INTERRUPTED · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

Power or branch changed. Inspect partial work first.

## 2026-12-12T21:44:10-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Corrected gem-rank instrumentation and paired dev evaluation

Evidence: Verified both models across 84 dev prompts and 101 gems. The clean pilot improved median rank by 2.34 percentage points, but the 95% paired interval crossed zero. Estimated MRR declined. The earlier pilot generated zero gems in 2,688 draws. All 59 tests passed.

Cost: 15.3 minutes of GPU scoring, 43 minutes 42 seconds elapsed, exceeding the iteration budget while completing the attached job. 28,672 Codex tokens.

Decision: build

Next: Retain `adapters/m0_clean_pilot_01` as a control. Run matched base sampling against `k59_clean84` and finish M0 measurements. Verified artifacts are `results/k60_base84.summary.json` and `results/k60_clean84.summary.json`.

No promotion, validation or test evaluation occurred. M3 remains unmet. No release package was created.

## 2026-12-13T02:08:02-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Matched base sampling and historical baseline instrumentation

Evidence: Verified 84 dev prompts and 2,688 draws per model. Both the base and clean pilot produced zero gems. Base validity was 38.32% versus 36.87% for the pilot. Deep Cut rates were 5.84% versus 5.21%. Both paired confidence intervals crossed zero.

The historical adapter passed its four-prompt smoke. Added private miss sampling and offline verification. All 63 tests passed.

Cost: 16.1 minutes of GPU generation, approximately 25 minutes elapsed.

Decision: build

Next: Complete historical M0 dev evaluation after confirming GPU availability. Automatic review rejected the retry because PID 36581 might still be active. The sandbox prevented independent process verification.

Retain `adapters/m0_clean_pilot_01` and `results/k61_base84.summary.json`. No promotion, validation or test evaluation occurred. M3 remains unmet. No release package was created.

## 2026-12-13T03:10:30-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Historical baseline measurement and training contamination audit

Evidence: Verified 84 dev prompts and 2,688 draws. Gem@1 was 0.86% (95% CI 0–2.57%), validity 59.64%, Deep Cut 26.60%, and estimated invention 4.04%.

All 23 gem hits came from one prompt whose gem appeared first in training. The 48 unseen prompts produced zero hits. The historical adapter’s rank improvement cannot support candidate selection.

All 70 tests passed. Both evaluation summaries and the private audit were verified.

Cost: 20.7 minutes of GPU work, 26 minutes 21 seconds elapsed, 42,524 Codex tokens.

Decision: build

Next: Retain `adapters/m0_clean_pilot_01`, `results/k62_hist84.summary.json` and `results/k62_rank84.summary.json`. Complete M0 validation instrumentation and recheck evaluation eligibility.

No validation, test evaluation or promotion occurred. M3 remains unmet. No release package was created.

## 2026-12-13T04:09:57-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Historical validation baseline and evaluation instrumentation

Evidence: Verified 61 validation prompts and 1,952 draws. Gem@1 and gem recall were zero. Validity was 57.12%, Deep Cut 9.32%, and estimated invention 6.43% (95% CI 2.13–11.44%).

Median gem rank percentile was 34.38% (95% CI 18.75–55.47%). Both validation summaries and the private audit passed verification. All 88 tests passed.

Cost: 16.1 minutes of GPU generation and scoring, 25 minutes 28 seconds elapsed, 73,275 Codex tokens.

Decision: build

Next: Retain `adapters/m0_clean_pilot_01`, `results/k63_hist61.summary.json` and `results/k63_rank61b.summary.json`. Build locked baseline instrumentation and verify single-answer latency on dev.

A December 12 test replay in another worktree warrants deferring test eligibility review until December 19 after 17:40 Pacific.

M0 remains incomplete. No test evaluation or promotion occurred. M3 remains unmet. No release package was created.

## 2026-12-13T04:52:21-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Single-answer latency and private package verification

Evidence: All 84 dev prompts returned nonempty answers within 20 seconds. Mean latency was 1.037 seconds (95% CI 0.980–1.096), maximum 1.899 seconds after loading.

The private preview at `releases/preview` reloaded offline and passed four synthetic smoke prompts. Checksums matched. All 96 tests passed.

Cost: 96 seconds of measured inference, 7 minutes 28 seconds elapsed, 46,085 Codex tokens, 88 MiB package.

Decision: build

Next: Retain `results/k64_time84.summary.json` and `adapters/m0_clean_pilot_01`. Implement resumable locked baseline evaluation and rehearse it on synthetic fixtures. Recheck test eligibility after December 19 at 17:40:22 Pacific.

M0 remains incomplete. No test evaluation or promotion occurred. The verified preview is ineligible for M3 release.

## 2026-12-13T05:47:14-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Resumable baseline evaluation and audit recovery

Evidence: Recovered 128 synthetic prompts with 32 draws each, preserving metrics and all 40 audit selections exactly. Replayed 84 saved dev prompts with zero repeated batches and identical bootstrap intervals. All 100 tests passed.

Cost: 2 minutes 13 seconds, 45,733 Codex tokens, zero GPU usage.

Decision: build

Next: Retain `results/k65_replay84.recovery.json` and `scripts/m0_resume.py`. Verify live MLX restart determinism on four dev prompts, then integrate cross-worktree reservations and ledger protection.

Test eligibility remains deferred until after December 19 at 17:40:22 Pacific. M0 remains incomplete. No promotion or M3 release occurred.

## 2026-12-13T06:51:33-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Live MLX restart determinism and ledger protection

Evidence: Both four-prompt dev runs reproduced all 128 ordered generations, 40 audit selections and bootstrap intervals exactly. Recovery repeated zero committed batches. All 103 tests passed.

Cost: 70.74 seconds of GPU generation, 5 minutes 53 seconds elapsed, 35,366 Codex tokens.

Decision: build

Next: Retain `results/k66_full4.summary.json` and `results/k66_resume4.summary.json`. Implement persistent cross-worktree baseline reservations and crash-safe ledger finalization.

Test eligibility remains deferred until after December 19 at 17:40:22 Pacific. M0 remains incomplete. No promotion or M3 release occurred.

## 2026-12-13T07:50:24-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Persistent cross-worktree reservations and crash-safe ledger recovery

Evidence: Four-prompt and 84-prompt dev rehearsals preserved every stored metric and confidence interval. Five simulated crashes recovered without duplicate ledger entries. Competing reservations were rejected. All 120 tests passed.

Cost: 4 minutes 38 seconds, 35,784 Codex tokens, zero GPU usage.

Decision: build

Next: Retain `results/k67_tx4.transaction.json` and `results/k67_tx84.transaction.json`. Integrate the verified transaction helper with resumable generation and audit recovery.

Test eligibility remains deferred until after December 19 at 17:40:22 Pacific. M0 remains incomplete. No promotion or M3 release occurred.

## 2026-12-13T08:49:25-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Integrated restart, audit recovery and ledger publication

Evidence: Four-prompt and 84-prompt dev rehearsals survived three interruptions each, preserving all archived metrics and confidence intervals with zero repeated batches and exactly one ledger row. All 123 tests passed. The 84-prompt audit used reconstructed sample slots because the complete miss population was unavailable.

Cost: Approximately four minutes, CPU only, zero GPU usage.

Decision: build

Next: Retain `results/k68_bound4.pipeline.json` and `results/k68_bound84.pipeline.json`. Connect the integrated recovery pipeline to live MLX generation and verify restart determinism.

Test eligibility remains deferred until after December 19 at 17:40:22 Pacific. M0 remains incomplete. No promotion or M3 release occurred.

## 2026-12-13T09:49:18-08:00 · CONTINUE · [20261212-195931-e8b05968](ideas/20261212-195931-e8b05968.md)

Branch `codex/krillion-20261212-195931-e8b05968`

M0 — Live MLX restart and audit recovery

Evidence: Run `k69_live4` resumed after two prompts and reproduced all 128 ordered generations, 40 audit selections and bootstrap intervals from `k66_full4`. Zero committed batches repeated. Exactly one ledger entry recorded. All 124 tests passed.

Cost: 3 minutes 5 seconds, 25,706 tokens, 36.93 seconds of GPU generation.

Decision: build

Next: Retain `results/k69_live4.summary.json` and `results/k69_live4.live/M0.restart.db`. Verify invention-label recovery against the actual 40-miss export before scaling.

Test eligibility remains deferred until after December 19 at 17:40:22 Pacific. M0 remains incomplete. No promotion or M3 release occurred.

## 2026-12-13 · Claude Code · Started · [sft-high-scale](ideas/sft-high-scale.md)

Branch `sft-high-scale`, worktree `.worktrees/sft-high-scale`. Repeats run 001's `sft_high` fine-tune on
Qwen2.5-7B-Instruct-4bit and a fresh 1.5B, both trained on the 657 dev-train prompts, and compares invention on
dev. Hypothesis, decision rule and method are in the idea note. A first launch at 12:38 was stopped after ~2 min
when the repo cleanup removed its worktree; nothing from it is used. The partial adapter is set aside as
`adapters/q15_sft_high_dev657.partial.*` on relaunch.

### 2026-12-13 · sft-high-scale attempt 1

1.5B fine-tune trained (`adapters/q15_sft_high_dev657`); `scale_q15_base_dev` valid 44.9% [38.0, 52.1], game pts
21.3 [16.4, 26.6]. Guard bug fixed. Paused by the human; remaining evals and 7B training scheduled for 23:00.
Details in the idea note.

### 2026-12-14 · sft-high-scale attempt 1 completed

All six dev runs done (02:03). Valid: 1.5B 44.9% → 8.5%, 7B 61.2% → 15.3%. Game pts: 1.5B 21.3 → 21.5, 7B 18.5 → 34.3.
Invention audit pending. Details in the idea note.
