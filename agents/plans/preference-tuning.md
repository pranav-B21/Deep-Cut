# Preference tuning (DPO, SimPO)

Train on pairs of answers to the same prompt, one preferred and one rejected, so the model learns which of the
real answers the game rewards most. Unlike RFT, the pairs can include gems the model never sampled, because both
answers in a pair are accepted sheet answers.

## Plan

- `GOAL.md` agenda item 3 (Dec 12) and [ideas/gem-preferences.md](../ideas/gem-preferences.md). Pair types:
  gem over Deep Cut on the same sheet; Deep Cut over Plankton or Too Clever; the model's own valid answers over
  its own invented ones (to protect validity).
- Penalties for answers missing from the sheet may only use sheets with at least 1,000 answers.
- `agents/research.md` cites [Rafailov et al.](https://arxiv.org/abs/2305.18290) for DPO, and notes that its
  evaluations covered language preferences, so the transfer to editorial gems is untested.

## How the training worked

1. Pairs (`scripts/prepare_dpo.py:65`): for each clean dev-train prompt, pair each gem with 4 Deep Cuts, 3
   Plankton or Too Clever answers and 2 Rare or Schooler answers from the same sheet, plus up to 2 Deep Cut over
   common pairs. Both answers in a pair are accepted sheet answers, and neither came from the model.
2. Reference: before training, score every chosen and rejected answer under the model with no adapter, and store
   those log-probabilities (`dpo_train.py:102`, which reuses the prompt's KV cache).
3. Loss (`dpo_train.py:65`): `margin = beta × [(log p(chosen) − ref(chosen)) − (log p(rejected) − ref(rejected))]`
   with beta 0.1, and `loss = −log sigmoid(margin)`. It starts at 0.69 (a coin flip) and falls as the chosen answer
   pulls ahead. Because each answer's gain is measured against the reference, the model can't win by raising both;
   it has to separate them. An anchor adds 0.15 × the per-token SFT loss on the chosen answer, which is direct
   training on gems the model may not know. SimPO (`--algo simpo`) drops the reference and uses
   `beta × (log p(chosen) − log p(rejected) − 0.5)`. It is implemented but no run used it.
4. Optimizer: AdamW, 10% linear warmup, then cosine decay to 10% of the peak learning rate, gradient clip 1.0.
   The LoRA layers are added by the script (`--lora-layers`, `--lora-rank`, `--lora-scale`, `--lora-keys`).

`dpo_q30b_gem_v1` (Qwen3-30B-A3B-4bit, from `adapters/dpo_q30b_gem_v1/adapter_config.json` and `train_log.jsonl`):
DPO on `dpo_gem_pairs.jsonl`, rank 16, scale 20, 16 layers, on the attention projections and `mlp.gate`. In this
mixture-of-experts model `mlp.gate` is the router that picks experts, so the expert weights were not adapted. It
ran 80 optimizer steps, peak lr 2e-5, about 1 hour. Over the last 20 steps it preferred the chosen answer on 83% of
pairs (preference loss 0.36). Batch size and gradient accumulation weren't saved. One possible reason for its
validity drop, not tested: 3,235 of the pairs push down Deep Cuts, which are real, valid answers.

## Experiments

Started Dec 13 by an agent session working on `rl-plan-optimized`. No eval yet.

- `scripts/prepare_dpo.py` builds pairs from the 657 dev-train prompts only, excluding dev, the dropped near-
  duplicates, val and test. It produced two files with the same 8,620 pairs over 657 prompts, one in gem-prompt
  format (`data/sft/dpo_gem_pairs.jsonl`) and one in list format (`data/sft/dpo_list_pairs.jsonl`):

  | Pair type | Pairs |
  |---|---|
  | gem over Deep Cut | 3,235 |
  | gem over common | 2,445 |
  | gem over mid tier | 1,651 |
  | Deep Cut over common | 1,289 |

  The "own valid over own invented" pairs from the plan are not built yet.
- `scripts/dpo_train.py`: MLX LoRA trainer for DPO or SimPO, with an optional NLL anchor.
- Smoke run `adapters/smoke_dpo_q7b_test`: 7B-4bit, 8 layers, rank 8, DPO beta 0.1, SFT weight 0.15, on the gem
  pairs, 5 steps. Preference loss stayed at about 0.69 (chance), as expected for 5 steps.
- Baselines for this track on dev, untouched 7B with the gem prompt ([base-models.md](base-models.md)):
  `q7b_base_gem_dev84` gem@1 0.11% [0, 0.33], valid@1 41.1%, Deep Cut+@1 6.1%; `q7b_base_gem_rank84` median gem
  percentile 34.6% [19.3, 50.2].

## What to watch

- Gem rank can improve without first-answer gains (`agents/research.md`). Report gem@1, `gem_recall@32` and gem
  rank together.
- 5,680 of the pairs have a gem as the preferred answer, including gems the model doesn't know. That is the same
  risk as [sft.md](sft.md): it may learn to prefer gem-like strings and invent them. Track the 40-miss invention
  audit.
- Compare against `m0_clean_pilot_01` and the untouched 7B at identical decoding with paired `--against` runs.
