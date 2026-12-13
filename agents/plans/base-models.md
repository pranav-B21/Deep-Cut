# Base models and prompting (no training)

Untouched base models, measured with different system prompts, temperatures and answer-time ranking. Every
training track compares against these numbers.

Models measured: `Qwen/Qwen2.5-1.5B-Instruct` and `mlx-community/Qwen2.5-7B-Instruct-4bit`. Nothing larger has
been run.

## Plan

- Run 001 (Nov 30) used the plain and "be obscure" prompts on the base model as the bar for fine-tuning.
- Step 2 of the RL plan ([rl.md](rl.md)), the answer-time loop: sample N answers, drop common ones by log-probability, keep the
  rarest. No training.
- Entries 002 and 004 (Dec 1-4): try a bigger model, since invention looked like a knowledge limit of the 1.5B.
- `GOAL.md` agenda item 2 (Dec 12): measure `gem_rank` and `gem_recall@32` for larger open models that answer
  within 20 s (14B-32B at 4-bit) before fine-tuning them. Idea record:
  [ideas/checkpoint-comparison.md](../ideas/checkpoint-comparison.md).

## Experiments

### Run 001: 1.5B, test split (Nov 30, Cursor)

128 test prompts, 16 samples at temp 1.0 plus 1 greedy answer.

| Run | Prompt | Valid | Pts per valid guess | Deep Cut+ share of valid | Game pts (first valid of 5) |
|---|---|---|---|---|---|
| `base_plain` | plain | 51% [46, 57] | 24 | 4% | 22.3 [18.6, 26.1] |
| `base_obscure` | obscure | 46% [41, 51] | 33 | 8% | 27.1 [22.5, 31.8] |

Hand audit of 30 `base_plain` misses: 7 invented, 11 wrong, 9 format, 3 alias. About 11% of guesses invented.
Format misses (real answers wrapped in a sentence) were 30% of misses.

### 1.5B vs 7B-4bit, val split (Dec 4, Claude Code, entry 004)

| | 1.5B plain | 7B plain | 1.5B obscure | 7B obscure |
|---|---|---|---|---|
| Valid | 52% | 72% | 45% | 33% |
| Pts per valid guess | 24 | 22 | 37 | 49 |
| Deep Cut share of valid | 1% | 3% | 8% | 20% |
| Game pts | 19.0 | 20.7 | 29.4 | 32.2 [24.8, 40.1] |

- `q7b4_obscure_t07_val`: the 7B obscure prompt at temp 0.7 raised validity to 37% (from 33%), cut drift into
  Chinese from 3.6% to 0.7% of completions, and left game points unchanged (32.1).
- Eyeballing 25 7B obscure misses found invented names (Vallbudhinyans, Temtemisu), real but wrong answers
  and Chinese mid-answer. Not hand-labeled.

### List-format prompts

| Run | Model | Split | List max | Notes |
|---|---|---|---|---|
| `base_native_list_test` | 1.5B | test | 13.23 | 0.50 valid unique guesses per list, Deep Cut+ 2.15% |
| base obscure, five 16-token calls | 1.5B | test | 27.34 | list sum 43.67, Deep Cut+ 4.69% |
| `base_native_list_val` | 1.5B | val | 13.4 | game pts 29.8 |
| `q7b4_native_list_v2_val` | 7B | val | 34.3 | game pts 33.1. Rerun after the parser fix (v1 kept only the last `<answer>` block) |

### Answer-time ranking (1.5B, val, Dec 1-3, Codex)

- `obscure_logp_val`: ranking sampled answers by low mean token log-probability cut list sum by 12.46
  [-24.34, -0.25] and valid answers per list by 0.56 vs plain sample order. Low log-probability picks invented
  strings as often as rare real ones.
- `obscure_sheet_oracle_val`: filters samples against the revealed sheet. A diagnostic upper bound, not a method.

### Dev split, first-answer metrics (Dec 12-13, Codex and others)

84 dev prompts, untouched 7B-4bit, semi-strict matching. See [evaluation.md](evaluation.md) for the protocol.

| Run | Prompt and decoding | valid@1 | Deep Cut+@1 | gem@1 | gem_recall@32 |
|---|---|---|---|---|---|
| `m0_base_dev84` | list, greedy | 46.4% (39/84) | 8.3% | 0 | |
| `k61_base84` | list, temp 0.7, 32 samples | 38.3% [30.4, 46.2] | 5.8% [3.1, 9.1] | 0 of 2,688 draws | 0 |
| `q7b_base_gem_dev84` | gem prompt, temp 0.7, 32 samples | 41.1% [32.9, 49.2] | 6.1% [2.8, 10.1] | 0.11% [0, 0.33] | 1.2% (1 of 84 prompts) |

Gem rank for the same model, median percentile of the gem among same-sheet answers (lower is better, 50% is
chance): `k60_base84` (list format) 39.5%; `q7b_base_gem_rank84` (gem prompt) 34.6% [19.3, 50.2], recall@100
29.8%.

`q7b_base_gem_dev84` holds the only gems any untouched model has produced on clean held-out prompts: 3 draws
on 1 prompt.

## What we learned

- The 7B knows more: plain-prompt validity is 20 points higher than the 1.5B's on val. Asked to be obscure, it
  gives much rarer valid answers but invents and drifts into Chinese more. Temp 0.7 cuts the drift.
- Prompting for obscurity raises points per valid guess and costs validity, at both sizes.
- Ranking by low log-probability hurts. Rare-looking and invented strings look the same to that signal.
- The base 7B ranks the gem above chance (about the 35th percentile) but almost never generates it.

## Not yet run

- Larger models (Qwen2.5-14B or 32B at 4-bit, Qwen3) within the 20 s budget. Measure `gem_rank` and
  `gem_recall@32` first ([ideas/checkpoint-comparison.md](../ideas/checkpoint-comparison.md)). Fine-tuning one
  after the gate passes: [bigger-models.md](bigger-models.md).
- A few-shot terse prompt as a fairer baseline, since 30% of base misses were real answers wrapped in sentences
  (Nov 30 plan, `next_steps.md` "Later").
- A steering vector toward rare answers: mean activation difference between rare and common answers to the same
  prompts, scored with the same harness (`next_steps.md` "Later"). Plan: [steering-vector.md](steering-vector.md).
- A hot/cold typing assistant from base-model log P(answer | prompt), which had Spearman 0.82 with tier in an
  early probe (`next_steps.md` "Later").
