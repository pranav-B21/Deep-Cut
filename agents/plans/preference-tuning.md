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
