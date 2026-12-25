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

**How the training worked** Plain SFT, the same as run 001 ([plans/sft.md](../plans/sft.md#how-the-training-worked)).
Each of the 22,484 rows is one Deep Cut or gem answer copied from a dev-train sheet, as the reply to the plain
prompt. The loss is next-token cross-entropy on the reply only. LoRA rank 16, scale 2.0, last 16 blocks,
attention and MLP projections, batch 32, lr 5e-5, 1,000 steps (about 1.4 passes over the data). The 1.5B trains in
bf16; the 7B is 4-bit with a full-precision adapter (QLoRA). Neither model produced any of the training answers, so
an answer it didn't know can only be learned as a shape.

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

### 2026-12-14 · Attempt 1 completed: all six runs on dev

The scheduled run started at 23:00 Dec 13 and finished at 02:03 Dec 14 with no errors. `adapters/q7b4_sft_high_dev657`
trained 23:05-01:56 (1,000 steps, ~3 h at ~18-22 tokens/s, GPU not shared): train loss 1.60 at step 1,000; dev loss
9.16 at start, 2.58 at step 200, lowest 2.56 at step 400, 2.65 at step 1,000 (mild overfit, as with the 1.5B).

All runs: 84 dev prompts × 16 samples at temp 1.0 + 1 greedy, plain prompt, `semi_strict`.

| Run | Valid | Pts per valid guess | Deep Cut+ share of valid | Game pts (first valid of 5) | Greedy valid |
|---|---|---|---|---|---|
| `scale_q15_base_dev` | 44.9% [38.0, 52.1] | 21.7 | 4.0% | 21.3 [16.4, 26.6] | 46.4% |
| `scale_q15_sft_high_dev` | 8.5% [6.1, 11.3] | 61.5 | 43.0% | 21.5 [14.6, 29.6] | 38.1% |
| `scale_q15_sft_high_it200_dev` | 9.1% [6.6, 12.1] | 60.9 | 36.9% | 15.2 [9.5, 21.5] | 34.5% |
| `scale_q7b4_base_dev` | 61.2% [52.9, 69.6] | 20.2 | 2.8% | 18.5 [14.3, 23.3] | 65.5% |
| `scale_q7b4_sft_high_dev` | 15.3% [11.8, 19.4] | 66.9 | 50.5% | 34.3 [26.5, 42.5] | 46.4% |
| `scale_q7b4_sft_high_it200_dev` | 15.9% [12.7, 19.7] | 60.0 | 41.1% | 27.1 [20.2, 34.6] | 52.4% |

**Against other dev runs** (per sampled first answer; decoding differs: these runs use the plain prompt at temp 1.0,
the others the gem or list prompt at temp 0.7, so only large gaps are meaningful):

| Model | Valid | Deep Cut+ | Gem | Gem in any sample |
|---|---|---|---|---|
| 7B list RFT `q7b4_rft_list_it100` (`k62_hist84`; trained on dev prompts, so inflated) | 59.6% | 26.6% | 0.9% | 1.2% |
| 7B base, plain (`scale_q7b4_base_dev`) | 61.2% | 1.7% | 0.1% | 1.2% |
| 7B base, gem prompt (`q7b_base_gem_dev84`) | 41.1% | 6.1% | 0.1% | 1.2% |
| Qwen3-14B base, gem prompt (`q14b_base_gem_dev84`) | 47.6% | 7.1% | 0.0% | 0.0% |
| Qwen3-30B-A3B base, gem prompt (`q30b_base_gem_dev84`) | 42.4% | 3.2% | 0.0% | 1.2% |
| 7B clean pilot (`k59_clean84`) | 36.9% | 5.2% | 0.0% | 0.0% |
| Qwen3-30B + DPO on gem pairs (`dpo_q30b_gem_v1_dev84`) | 15.8% | 9.1% | 0.1% | 2.4% |
| 7B `sft_high` (`scale_q7b4_sft_high_dev`) | 15.3% | 7.7% | 0.1% | 1.2% |
| 1.5B `sft_high` (`scale_q15_sft_high_dev`) | 8.5% | 3.6% | 0.0% | 0.0% |

**Reading, before the audit**
- Both sizes lose most validity after `sft_high`: 1.5B 44.9% → 8.5%, 7B 61.2% → 15.3%. The 7B keeps more (validity
  CIs just about don't overlap: [6.1, 11.3] vs [11.8, 19.4]), but size did not prevent the collapse.
- The 7B fine-tune raises game score over its base (34.3 vs 18.5, CIs don't overlap); the 1.5B's doesn't (21.5 vs
  21.3). The 7B's few valid answers are rare enough that the first valid one of five scores well.
- Per first answer, the 7B fine-tune's Deep Cut+ rate (7.7%) is no better than prompting untouched 7B-30B models for a
  gem (3-7%) at 2.5-3x the validity, and far below the 7B list RFT (26.6%). The rarity gain per valid answer is
  offset by the loss of valid answers.
- DPO on gem pairs (Qwen3-30B, other session) shows the same collapse (42.4% → 15.8% valid): training toward answers
  the model doesn't produce itself costs validity whatever the method.
- The step-200 checkpoints behave like step 1,000, so stopping early doesn't help.
- Not yet decided: the decision rule is on invented answers. Many misses on small dev sheets are real answers the
  sheet lacks (21 of 40 in the Codex audit of 7B RFT dev misses), so the invented share can differ from the miss rate.

**Evidence** Run IDs above; summaries in `results/scale_*.summary.json`; 30 seeded misses per run in
`results/scale_*.audit.jsonl` (unlabeled); log `results/sft_high_scale_pipeline.log`; adapters
`adapters/q15_sft_high_dev657{,_it200}`, `adapters/q7b4_sft_high_dev657{,_it200}`.

**Next** Hand-label the 6 × 30 audits (I/W/F/A), compute invented share of guesses with CIs, apply the decision rule.

**Decision** refine

### 2026-12-17 · Invention audit and decision

Hand labels (subagents, `labeler: agent`; each miss checked against Wikipedia when unsure; I = doesn't exist, W =
real but doesn't fit, F = valid answer in extra words, A = real and fits but spelled differently or missing from
the sheet). 30 misses per run. Invented share of guesses = miss rate × I share. Miss rates come from the summaries,
whose first answers were scored with fuzzy matching (the `evaluate.py` bug fixed today), so they are slightly low.
Claude Code spot-checked 20 labels and agreed with 19.

| Run | Valid | I / W / F / A | Invented share of guesses | Real-and-fits share of misses |
|---|---|---|---|---|
| `scale_q15_base_dev` | 44.9% | 7 / 12 / 6 / 5 | 12.9% [6.0, 22.7] | 33% |
| `scale_q15_sft_high_dev` | 8.5% | 18 / 9 / 0 / 3 | **54.9% [38.6, 69.6]** | 10% |
| `scale_q15_sft_high_it200_dev` | 9.1% | 19 / 7 / 0 / 4 | 57.6% [41.2, 71.8] | 13% |
| `scale_q7b4_base_dev` | 61.2% | 10 / 6 / 5 / 9 | 12.9% [7.5, 19.9] | 47% |
| `scale_q7b4_sft_high_dev` | 15.3% | 19 / 7 / 0 / 4 | **53.6% [38.5, 66.1]** | 13% |
| `scale_q7b4_sft_high_it200_dev` | 15.9% | 12 / 14 / 0 / 4 | 33.6% [20.7, 48.5] | 13% |

**Decision (rule set before running): size doesn't fix it.** After the identical fine-tune the 7B invents 53.6% of
its guesses and the 1.5B 54.9%, within 10 points of each other; both bases invent ~13%. The 7B keeps more validity
(15% vs 9%) only because it starts higher. Sheet gaps explain little of the fine-tunes' misses (10-13% are real
answers that fit), so the collapse is real, not a matching artifact. This matches Gekhman et al. 2024: fine-tuning on
answers the model doesn't know teaches it to invent. Plain SFT on sheet answers is a dead end at any size we can run;
train only on answers the model already produces (RFT), as `agents/next_steps.md` does. The step-200 7B checkpoint's
lower invention (33.6%) is within noise of step 1,000.

Caveat: the labelers used a narrower I than `CLAUDE.md` ("not a real thing, or not a valid answer"). Counting W as
well, invalid-and-not-a-sheet-gap is ~73% of guesses for both 7B fine-tunes. Run 001's ~61% used the broader rule.

**Decision** stop (direction closed)

