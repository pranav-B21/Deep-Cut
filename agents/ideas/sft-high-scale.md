# Does a bigger model invent less after high-tier SFT?

Proposed 2026-12-13 · [Agent logbook](../logbook.md) · branch `sft-high-scale`, worktree `.worktrees/sft-high-scale`

This picks up the project's original question (Nov 30): fine-tune on high-scoring answers, and does the model
get better at rare answers or learn to invent? Run 001 answered it for Qwen2.5-1.5B only: `sft_high` raised
points per valid guess from 24 to 69 but cut validity from 51% to 13%, and a 30-miss audit put invention at
~61% of guesses vs ~11% for the base. Entry 002 suggested the cause is a knowledge limit of the 1.5B. This is
off the `GOAL.md` gem agenda; requested by the human on 2026-12-13.

**Hypothesis** Invention after `sft_high` is a knowledge limit. Qwen2.5-7B knows more (plain valid 72% vs 52% on
val, entry 004), so after the identical fine-tune it invents less and keeps more validity than the 1.5B.

**Alternative** Fine-tuning on answers the model doesn't know teaches it to invent regardless of size
([Gekhman et al. 2024](https://arxiv.org/abs/2405.05904)). Then the 7B's invention rate stays near the 1.5B's.

**Expected effect** 7B `sft_high` invents less than 1.5B `sft_high`, but more than 7B base. Point guess: 1.5B
~55-60% of guesses invented, 7B ~35-50%. Both fine-tunes raise Deep Cut share of valid guesses.

**Decision rule (set before running)**
- 7B invention at most half the 1.5B's, with a non-overlapping CI on validity: knowledge limit supported; repeat at
  14B to see if the trend continues.
- 7B invention within ~10 points of the 1.5B's: size doesn't fix it; plain SFT on sheet answers is a dead end at
  any size we can run, and rejection-sampling-style data (train only on what the model knows) is the way.
- In between: report as partial, within noise where CIs overlap.

**Method**
- Data: `sft_high_dev657`, built by `scripts/prepare_sft_dev.py`. Same recipe as `sft_high` (48 Deep Cut or
  100-point answers per prompt, seed 0) but only from the 657 dev-train prompts (before Oct 18), so dev stays
  held out. 22,484 examples (479 gems). Loss-monitoring file uses dev prompts; no checkpoint is chosen by it.
- Training: `configs/lora.yaml` settings for both sizes (LoRA rank 16, 16 layers, batch 32, LR 5e-5,
  1,000 iterations, seed 0), checkpoints every 100. Only the model differs:
  `configs/lora_q15_sft_high_dev657.yaml` (Qwen2.5-1.5B-Instruct, bf16) and
  `configs/lora_q7b4_sft_high_dev657.yaml` (Qwen2.5-7B-Instruct-4bit, QLoRA).
- Primary checkpoint: iteration 1,000, as in run 001. Secondary: iteration 200, where 001's val loss plateaued.
  Both reported; neither selected on dev results.
- Eval: six runs on dev (84 prompts), same harness and settings as 001:
  `scripts/evaluate.py --split dev --style plain --samples 16 --temp 1.0 --match-mode semi_strict`
  (`--split dev` added on this branch). Runs: `scale_q15_base_dev`, `scale_q15_sft_high_dev`,
  `scale_q15_sft_high_it200_dev`, `scale_q7b4_base_dev`, `scale_q7b4_sft_high_dev`,
  `scale_q7b4_sft_high_it200_dev`. No val or test.
- Invention: 30 misses per run from `scripts/audit_sample.py`, hand-labeled I/W/F/A (`labeler: agent`).
  Invented share of guesses = miss rate × share of audited misses labeled I.
- Pipeline: `scripts/run_sft_high_scale.sh` (resumable; waits for any other GPU job before each step).

**Caveats** The 7B is 4-bit (QLoRA) and the 1.5B is bf16, so size and quantization are confounded. Dev sheets are
smaller than test sheets (median 925), so more real answers will miss the sheet; the audit separates these.
30-miss audits give wide intervals (±~17 points on the I share).

**Cost** Measured in a 20-step smoke test: the 7B trains at ~16 s/step at batch 32, so 1,000 steps ≈ 4.5 h plus
~12 min of loss evals. 1.5B ≈ 40 min (run 001). Six evals ≈ 30 min. 6 × 30 hand labels.

**Evidence** Pending (first attempt below).

### 2026-12-13 · Attempt 1: 1.5B trained, 1 of 6 evals done; rest scheduled overnight

- **12:38, first launch:** stopped after ~2 min because the repo cleanup (commit `c3c9092`) removed every worktree,
  including this one. Recreated on `c3c9092`. The partial adapter was set aside as
  `adapters/q15_sft_high_dev657.partial.1797195033`.
- **12:53-13:55, `adapters/q15_sft_high_dev657` trained** (1.5B, 1,000 iterations, checkpoints every 100; step-200
  copy in `adapters/q15_sft_high_dev657_it200`). Train loss 2.59 (step 50) → 1.89 (step 1,000). Loss on
  dev prompts: 8.26 at start, 2.78 at step 200, 2.86 at step 1,000 (mild overfit, as in run 001). Speed fell from
  ~88 to ~45 tokens/s after step 200 while another session's Qwen3-14B gem-rank eval shared the GPU, so training
  took 61 min instead of ~40.
- **14:05, `scale_q15_base_dev`** (1.5B base, dev, 84 prompts × 16 samples + greedy, `semi_strict`):

  | | `scale_q15_base_dev` | run 001 `base_plain` (test, for reference) |
  |---|---|---|
  | Valid | 44.9% [38.0, 52.1] | 51% [46, 57] |
  | Points per valid guess | 21.7 | 24 |
  | Deep Cut+ share of valid | 4.0% | 4% |
  | Game pts (first valid of 5) | 21.3 [16.4, 26.6] | 22.3 [18.6, 26.1] |

  Close to run 001, so dev measures the same behavior. 30 misses saved in `results/scale_q15_base_dev.audit.jsonl`,
  not yet labeled.
- **Failure:** the pipeline exited silently after that eval, twice (14:05 and 14:49). Cause: a bug in
  `scripts/gpu_guard.sh`. When the GPU was free on the first check, `guard` returned the failing status of
  `[ $waited = 1 ] && log ...`, and `set -e` stopped the script. Fixed (`return 0`) and tested. A signal trap and
  removal of partial eval output were added too.
- **Paused by the human at 14:57** to run overnight. `scripts/schedule_overnight.sh` starts the pipeline at 23:00
  under `caffeinate -i`; it skips finished steps.

**Next** Overnight: 1.5B fine-tune evals (final and step 200), 7B base eval, 7B training (~4.5 h alone on the GPU),
7B evals. Then hand-label 6 × 30 audits and apply the decision rule.
