# Supervised fine-tuning (SFT) on sheet answers

LoRA fine-tuning on answers copied from the training answer sheets. The model is trained on answers whether or
not it already knew them. Compare [rejection-sampling.md](rejection-sampling.md), which trains only on answers
the model produced itself.

## Plan

The project's first question (Nov 30): if you fine-tune on high-scoring Krillion answers, does the model get
better at rare answers, or does it learn to make things up?

## Experiments

### Run 001: `sft_all` and `sft_high` on 1.5B (Nov 30, Cursor)

Setup:
- Model: `Qwen/Qwen2.5-1.5B-Instruct`, LoRA rank 16 on all attention and MLP projections, 16 layers
  (`configs/lora.yaml`), 1,000 iterations, about 40 min per run.
- Data: 48 answers per train prompt (755 prompts). `sft_all` samples from the whole sheet. `sft_high` uses
  only Deep Cut and Krillion answers.
- Val loss fell from 8.3 to about 3.0 by step 200 and stayed flat, so training ran 5x longer than needed.
- Eval: 128 test prompts, 16 samples at temp 1.0 plus 1 greedy answer. Base rows are from
  [base-models.md](base-models.md).

| Run | Valid | Pts per valid guess | Deep Cut+ share of valid | Game pts (first valid of 5) | Greedy pts |
|---|---|---|---|---|---|
| `base_plain` | 51% [46, 57] | 24 | 4% | 22.3 [18.6, 26.1] | 12.8 |
| `base_obscure` | 46% [41, 51] | 33 | 8% | 27.1 [22.5, 31.8] | 14.6 |
| `sft_all` | 18% [15, 21] | 56 | 34% | 27.8 [22.2, 33.7] | 18.5 |
| `sft_high` | 13% [11, 16] | 69 | 54% | 22.5 [17, 28.6] | 21.5 |

Hand audit of 30 misses: `sft_high` 21 invented, 7 wrong, 2 alias, so about 61% of its guesses were invented,
against about 11% for `base_plain`.

Later list-format evals on val (Dec 1-3): `sft_all_list_val` had list validity 8.6% and list max 4.5;
`sft_high_list_val` had 8.2% and 5.3. The 1.5B base scored 13.4 list max on the same prompts.

## What we learned

- SFT on sheet answers teaches the style of rare answers, not the facts behind them. Valid answers got rarer,
  but most guesses became invented ones, and game score did not improve.
- This matches [Gekhman et al. 2024](https://arxiv.org/abs/2405.05904): fine-tuning on facts the model doesn't
  know raises hallucination.
- Don't start RL from `sft_high` (13% valid). RFT became the warm start instead.

## In progress: does a bigger model invent less after the same fine-tune? (`sft-high-scale`)

Set up Dec 13 by the `krillion-experiments` Claude session. Run 001 only tested the 1.5B.

- Hypothesis: invention after `sft_high` is a knowledge limit, so the 7B, which knows more, invents less.
  Alternative: training on unknown answers teaches invention at any size.
- Predicted: 1.5B about 55-60% of guesses invented, 7B about 35-50%.
- Decision rule, set before running: if the 7B's invention is at most half the 1.5B's, with non-overlapping
  validity CIs, the knowledge-limit explanation holds and 14B is next. If the two are within about 10 points,
  plain SFT is a dead end at any size we can run, and RFT-style data is the way forward.
- Method: same recipe as `sft_high` (48 Deep Cut or Krillion answers per prompt, seed 0), trained only on the 657
  dev-train prompts (`data/sft/sft_high_dev657`, 22,484 rows), 1,000 iterations with checkpoints every 100.
  The two models are 1.5B bf16 and 7B-4bit (QLoRA). Four cells on the 84 dev prompts: each base and each
  fine-tune. The main checkpoint is iteration 1,000, with 200 as a secondary.
- Leakage check (Dec 13): all 22,484 training rows map to dev-train prompts, and no dev prompt shares its text
  with a training prompt.
- Caveats: the 7B is 4-bit and the 1.5B is bf16, so size and quantization are confounded. Dev sheets are small
  (median 925 answers), so many real answers miss the sheet. In the Codex audit of 40 dev misses from the 7B
  RFT adapter, 21 were real answers missing from the sheet.
- Status (Dec 13, 15:00): recreated on branch `sft-high-scale` (worktree `.worktrees/sft-high-scale`, idea note
  [ideas/sft-high-scale.md](../ideas/sft-high-scale.md)). The 1.5B fine-tune is trained
  (`adapters/q15_sft_high_dev657`, plus `_it200`): train loss 2.59 → 1.89, dev loss 2.78 at step 200 and 2.86 at
  1,000. One of six evals is done. `scale_q15_base_dev`: valid 44.9% [38.0, 52.1], 21.7 pts per valid guess,
  Deep Cut+ 4.0% of valid, game pts 21.3 [16.4, 26.6], close to run 001's `base_plain` on test. The rest runs
  overnight from 23:00 (`scripts/schedule_overnight.sh`): the 1.5B fine-tune evals, the 7B base eval, 7B training
  (~4.5 h) and the 7B evals. Results by about 6 am Dec 14, then 6 × 30 hand-labeled misses.
- Eval harness: `scripts/evaluate.py --split dev --style plain --samples 16 --temp 1.0 --match-mode semi_strict`
  (`--split dev` added on the branch), the same harness as run 001, so the cells compare with it directly.
  `scripts/audit_sample.py` saves 30 seeded misses per run for the invention audit.
