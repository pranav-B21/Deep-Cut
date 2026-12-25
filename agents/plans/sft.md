# Supervised fine-tuning (SFT) on sheet answers

LoRA fine-tuning on answers copied from the training answer sheets. The model is trained on answers whether or
not it already knew them. Compare [rejection-sampling.md](rejection-sampling.md), which trains only on answers
the model produced itself.

## Plan

The project's first question (Nov 30): if you fine-tune on high-scoring Krillion answers, does the model get
better at rare answers, or does it learn to make things up?

## How the training worked

All runs train a LoRA adapter and leave the base weights frozen. Each adapted layer gets two small matrices
A and B (rank 16) beside its frozen weight W, and its output becomes `W·x + scale·B·A·x`. Only A and B learn. The
adapter covers the last 16 transformer blocks: attention q, k, v, o and MLP gate, up, down (`configs/lora.yaml`,
scale 2.0, dropout 0.05). On the 7B-4bit model the frozen weights are quantized, so this is QLoRA.

1. Data (`scripts/prepare.py:26`): for each train prompt, pick up to 48 answers at random from its sheet
   (`sft_all`: any tier; `sft_high`: only Deep Cut and gem). Each answer becomes its own chat example: the plain
   system prompt (`krillion/prompts.py:3`), the Krillion prompt, and the sheet answer as the reply. 33,428 rows for
   `sft_all`, 26,784 for `sft_high`, 22,484 for `sft_high_dev657`.
2. Loss: next-token cross-entropy on the reply tokens only (`mask_prompt: true`). Each step raises the probability
   of that sheet answer after that prompt.
3. Settings (`configs/lora.yaml`, run with `mlx_lm.lora`): batch 32, 1,000 steps, learning rate 5e-5, about
   32,000 examples seen, about one pass over `sft_all` and 1.2 over `sft_high`.

Why it invents: a prompt has 48 different targets, and the model has never heard of most of them. It can't lower
the loss by recalling facts it lacks, so it lowers it by learning what rare answers look like (length, capitalization,
unusual proper nouns). At test time it writes strings with that shape whether or not they're real. RFT uses the
same loss and trainer with different data ([rejection-sampling.md](rejection-sampling.md)).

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
- Status (Dec 14): all six runs done (adapters `q15_sft_high_dev657`, `q7b4_sft_high_dev657`, each with `_it200`).
  Invention audit pending, so the decision rule isn't applied yet. Idea note:
  [ideas/sft-high-scale.md](../ideas/sft-high-scale.md).

  | Run (dev, 84 prompts, 16 samples, temp 1.0) | Valid | Pts per valid guess | Deep Cut+ share of valid | Game pts (first valid of 5) |
  |---|---|---|---|---|
  | `scale_q15_base_dev` | 44.9% [38.0, 52.1] | 21.7 | 4.0% | 21.3 [16.4, 26.6] |
  | `scale_q15_sft_high_dev` | 8.5% [6.1, 11.3] | 61.5 | 43.0% | 21.5 [14.6, 29.6] |
  | `scale_q7b4_base_dev` | 61.2% [52.9, 69.6] | 20.2 | 2.8% | 18.5 [14.3, 23.3] |
  | `scale_q7b4_sft_high_dev` | 15.3% [11.8, 19.4] | 66.9 | 50.5% | 34.3 [26.5, 42.5] |

  Step-200 checkpoints: 1.5B 9.1% valid, 15.2 game pts; 7B 15.9% valid, 27.1 game pts.
- What it shows so far: both sizes lose most validity after the same fine-tune (the 7B keeps more, 15% vs 8.5%, but
  still drops from 61%). The 7B's game score rises (34.3 vs 18.5, CIs don't overlap); the 1.5B's doesn't. Per first
  answer, the 7B fine-tune is Deep Cut+ 7.7% of the time, no better than prompting untouched 7B-30B models for a gem
  (3-7%) at 2.5-3x the validity, and far below the 7B list RFT (26.6% on dev, inflated by training on dev prompts).
  Comparison table against all dev runs in the idea note.
- Eval harness: `scripts/evaluate.py --split dev --style plain --samples 16 --temp 1.0 --match-mode semi_strict`
  (`--split dev` added on the branch), the same harness as run 001, so the cells compare with it directly.
  `scripts/audit_sample.py` saves 30 seeded misses per run for the invention audit.
