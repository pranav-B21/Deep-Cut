# Rejection-sampling fine-tuning (RFT)

Sample many answers from the model on train prompts, keep the ones that are on the sheet, and fine-tune on
those. The model learns to say rare things it already knows, instead of copying answers it doesn't know
([sft.md](sft.md)). This is the recipe behind the best model so far.

## Plan

- Nov 30 plan (`agents/next_steps.md`): for each train prompt, sample about 64 answers at temp 1.0, keep sheet
  matches, weight toward high tiers, LoRA for about 300 iterations. Success meant game points above the obscure
  baseline (27) while keeping validity at or above base (about 51%).
- Step 0 of the RL plan ([rl.md](rl.md)): RFT as the validity-preserving warm start before GRPO. Its "List-format warm start"
  section added a variant that trains on ranked lists of accepted answers.
- `GOAL.md` agenda items 4 and 5 (Dec 12): gem-weighted rejection sampling, and short `<think>` reasoning
  trained the same way. See "Planned" below.

## How the training worked

All runs train a LoRA adapter and leave the base weights frozen. Each adapted layer gets two small matrices
A and B (rank 16) beside its frozen weight W, and its output becomes `W·x + scale·B·A·x`. Only A and B learn. The
adapter covers the last 16 transformer blocks: attention q, k, v, o and MLP gate, up, down (`configs/lora.yaml`,
scale 2.0, dropout 0.05). On the 7B-4bit model the frozen weights are quantized, so this is QLoRA.

RFT uses the same loss and trainer as [SFT](sft.md#how-the-training-worked). Only the data differ.

1. Sample (`scripts/prepare_rft.py`): ask the model each train prompt many times at temp 1.0, up to 24 tokens.
   The 1.5B drew 64 times per prompt with the plain prompt; the 7B drew 32 times with the obscure prompt
   (`--style obscure`).
2. Filter (`prepare_rft.py:15-27`): keep answers that strictly match the sheet, dropping duplicates. Keep every
   Rare, Deep Cut and gem, 35% of Schooler, and 10% of Plankton and Too Clever, which tilts the data toward rare
   answers. The kept row uses the model's own spelling, not the sheet's.
3. Train: LoRA SFT on those rows, loss on the reply only.

Why it keeps validity: every target already had real probability under the model, because the model wrote it.
Training raises rare answers the model already knows instead of teaching new strings. This is one round of expert
iteration (sample, filter by a verifier, retrain), with the answer sheet as the verifier.

List format (`scripts/prepare_list_rft.py`): group each prompt's kept answers, sort by sheet score from high to
low, keep the top 5, and write them as `<answer>`, one `- answer` per line, `</answer>` under the list system prompt
(`krillion/prompts.py:35`). Prompts with fewer than 2 distinct kept answers are dropped. Because of the sort, the
first line is always the rarest answer the model knew, so the model learns to lead with it. The 1.5B list run
continued from `sft_rft_valbest` (batch 4, 100 iterations). The 7B list run started fresh on 382 lists
(`configs/lora_7b4_list.yaml`: batch 8, lr 5e-5), and its val loss was lowest at iteration 100.

## Experiments

### 1. Plain RFT on 1.5B: `sft_rft`, `sft_rft_valbest` (Dec 1-3, Codex)

- 64 draws per train prompt with the plain prompt. Kept 1,598 train rows and 191 val rows, including 225 Deep
  Cuts and 8 Krillions.
- Batch 8, 4-way gradient accumulation, 300 microbatches (75 updates). The first attempt hit a Metal
  out-of-memory error because an eval was running at the same time. Val loss was 0.828 at microbatch 200 and
  0.833 at 300; the checkpoint at 200 became `sft_rft_valbest`.

| Run | Split | Valid | Game pts | Paired difference |
|---|---|---|---|---|
| `rft_plain_val` | val | 56.9% | 21.9 | base plain: 52.5%, 19.0 |
| `rft_plain_test` | test | 57.5% | 26.48 | vs plain base +5.82 [1.33, 10.43]; vs obscure base +1.91 [-3.01, 6.72] |

In list mode the single-answer RFT gave no gain: test list max 12.98 vs base 13.23.

### 2. List-format RFT on 1.5B: `sft_rft_list` (Dec 1-3, Codex)

- Continued from `sft_rft_valbest` on 364 lists of accepted answers (33 val), up to 5 distinct answers per
  prompt ordered by sheet score, 50 optimizer updates.

| Run | Split | List max | List sum | Other |
|---|---|---|---|---|
| `rft_list_format_val` | val | 32.2 [28.5, 35.8] | 55.5 | game pts 36.2, multiple answers in 974 of 976 completions |
| list-format RFT on test | test | 32.93 | 56.72 | 1.80 valid guesses per list, Deep Cut+ 6.98%, one Krillion hit |

On test, paired against the base obscure prompt with the same 80-token budget: list max +5.59 [1.36, 9.79],
list sum +13.05 [5.01, 21.02], valid guesses per list +0.36 [0.18, 0.53].

### 3. List RFT on 7B-4bit: `q7b4_rft_list`, `q7b4_rft_list_it100` (Dec 4, Claude Code, entry 007)

- Sampled with the obscure prompt, 32 samples per prompt (about 85 min). Kept 1,589 train rows: 649 Deep Cut,
  40 Krillion, 694 Rare (the 1.5B plain run kept 225 Deep Cut and 8 Krillion). Built 382 train lists and 34 val
  lists.
- `configs/lora_7b4_list.yaml`: batch 8, 400 iterations, lr 5e-5. Val loss went from 4.09 to 1.05 at iteration
  100, then rose to 1.28, 1.35 and 1.56 while train loss fell to 0.03. It overfits after 100, so the iteration
  100 checkpoint was kept.

| Val, 61 prompts | 1.5B base | 1.5B list RFT | 7B base | 7B list RFT |
|---|---|---|---|---|
| List max | 13.4 | 32.2 | 34.3 | 41.5 [36.5, 46.4] |
| Game pts (first valid of 5) | 29.8 | 36.2 | 33.1 | 44.8 [37.5, 52.1] |
| Greedy pts | 19.4 | 17.2 | 18.9 | 31.9 [24.4, 39.5] |
| List valid rate | 36% | 52% | 30% | 46% |
| Lists with Deep Cut+ | 2.3% | 5.1% | 19.0% | 18.4% |

Paired, 7B list RFT minus 1.5B list RFT: list max +9.3 [4.8, 13.8], greedy +14.7 [7.0, 22.3]. Minus 7B base:
game pts +11.7 [3.4, 20.5]. Chinese drift fell to 2.4% of completions (base 8.6%).

Caveats: the checkpoint was picked on val loss, it has never been run on test, and 36 of its training prompts
are now in the dev split, so its dev scores are contaminated.

Later measurements of this adapter under the `GOAL.md` protocol (Codex, Dec 13; temp 0.7, 32 samples, first
answer):

| Run | Split | valid@1 | Deep Cut+@1 | gem@1 | Invented@1 (40-miss audit) | Gem rank (median percentile) |
|---|---|---|---|---|---|---|
| `k62_hist84` | dev (contaminated) | 59.6% [51.0, 68.2] | 26.6% [18.9, 35.3] | 0.86% [0, 2.57] | 4.0% [0.9, 8.0] | 32.4% (`k62_rank84`) |
| `k63_hist61` | val | 57.1% [49.9, 64.6] | 9.3% [6.0, 13.1] | 0 | 6.4% [2.1, 11.4] | 34.4% [18.8, 55.5] (`k63_rank61b`) |

All 23 gem hits on dev came from one prompt whose gem was a first-answer target in this adapter's training
data. The 48 dev prompts it never saw produced zero.

### 4. Clean control on 7B-4bit: `m0_clean_pilot_01` (Dec 12, Codex)

- The 7B lists from experiment 3, filtered to the 657 dev-train prompts: 339 examples, 32 with a gem in first
  position. 8 LoRA layers, rank 16, batch 4, 16 updates, seed 0.

| Run | Decoding | valid@1 | Deep Cut+@1 | gem@1 |
|---|---|---|---|---|
| `m0_base_dev84` vs `m0_pilot_dev84` | list, greedy | 46.4% vs 48.8% | 8.3% vs 3.6% | 0 vs 0 |
| `k61_base84` vs `k59_clean84` | list, temp 0.7, 32 samples | 38.3% vs 36.9% | 5.8% vs 5.2% | 0 vs 0 |

Paired CIs all cross zero (greedy validity -8.3 to +13.1 points). Gem rank 37.1% vs base 39.5%, paired CI
crossing zero. No improvement; kept as a clean control.

## What we learned

- RFT keeps validity where SFT broke it: 57.5% valid on test vs 13% for `sft_high`.
- List format matters for list metrics. The single-answer RFT gave no list gain.
- RFT on the 7B is the best model on every val metric, but it has not produced a gem on prompts it wasn't
  trained on.
- The 7B list RFT overfits after 100 iterations. Pick checkpoints on dev metrics, not val loss alone.
- A 16-update pilot on 339 clean examples is too small to move anything.

## Planned

- Gem-weighted RFT (`GOAL.md` agenda 4, [ideas/rejection-sampling.md](../ideas/rejection-sampling.md)): weight
  kept samples toward gems and Deep Cuts, and train the first answer to be the pick.
- Short reasoning traces (`GOAL.md` agenda 5, [ideas/reasoning.md](../ideas/reasoning.md)): a brief `<think>`
  that rules out common answers, brainstorms real quirky candidates and picks one. Train by rejection sampling on
  train prompts whose final answer was a Deep Cut or gem. Must stay under 20 s per prompt. Plan:
  [reasoning-traces.md](reasoning-traces.md).
- Expert iteration: sample, keep verified high-tier answers, retrain, and repeat only while dev improves
  (`agents/research.md`, after Anthony et al.).
- Before a val promotion, retrain the winning recipe on all of train (`GOAL.md`).
- `WikiToolBox` may be used at training time to filter candidate answers (`GOAL.md`), which could help keep
  real answers that are missing from small sheets.

## How to rerun the 1.5B runs

From the deleted `RL_PLAN.md` ("Run phases 0-3" and "List-format warm start"), from the repository root with `.venv` active:

```bash
python -m scripts.prepare_rft
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_rft --adapter-path adapters/sft_rft --iters 300
python -m scripts.evaluate --name rft_plain_val --adapter adapters/sft_rft --split val

python -m scripts.prepare_list_rft
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_rft_list \
  --resume-adapter-file adapters/sft_rft_valbest/adapters.safetensors \
  --adapter-path adapters/sft_rft_list --batch-size 4 --grad-accumulation-steps 2 \
  --iters 100 --val-batches 8 --steps-per-eval 50 --save-every 50
python -m scripts.evaluate --name rft_list_format_val --style list \
  --adapter adapters/sft_rft_list --split val --generation-batch-size 64
```

The 7B run used `scripts/prepare_rft.py --style obscure` with 32 samples per prompt, then `prepare_list_rft.py`
and `configs/lora_7b4_list.yaml`. Its adapter folder records the exact settings.
