# Next steps

## New direction (Dec 7, 2026): a player that learns the game day by day

Goal (see `CLAUDE.md`): learn the game from each revealed day, store that knowledge, get better as days
accumulate, and score high on a set of prompts when asked (a daily game is 7 prompts, max 700).

**Why it should work.** Past sheets predict later ones when the context matches. For Nov 1-30 prompts vs
everything earlier (Spearman, old tier vs new tier of the same answer):

| matched on | Spearman |
|---|---|
| any earlier prompt | 0.38 |
| same category | 0.52 |
| a related earlier prompt (≥5% answer overlap) | 0.66 |

83% of later plankton answers were already on an earlier sheet, but only 9% of Deep Cut answers were.
Answers that were plankton on a related prompt are Deep Cut only 2% of the time. About 1 in 3 new prompts
(62/189) has a related earlier prompt, and that share should grow with more days. All 12 categories recur.
So memory mainly tells the player what to avoid and which entities are real; finding new rare answers is still
the model's job.

**Plan**

1. **Knowledge base** (`knowledge/`, rebuilt deterministically from days < D):
   - game rules learned from data: tier → points, sheet size and tier mix per category, matcher quirks;
   - player memory: each answer's popularity, per category and per prompt (an avoid list and a known-real list);
   - prompt index: past prompts and sheets, to retrieve related ones;
   - playbook: short per-category lessons a model drafts after each day; keep stats-based parts primary.
   Check: does it predict the next day's tiers better as it grows? No GPU needed.
2. **Walk-forward replay harness**: for each day D, build knowledge from days < D, play D's 7 prompts,
   score, log a per-day total. Baseline: the frozen 7B list fine-tune (`adapters/q7b4_rft_list_it100`).
3. **Player** (`scripts/play.py`): take a set of prompts, retrieve related prompts, category profile and
   playbook, generate candidates with the 7B list fine-tune, re-rank with memory (drop known-common, prefer
   known-real), output one answer plus backups per prompt.
4. **Periodic retraining**: every N days, rebuild the RFT/list fine-tune on all data so far; compare
   learning curves with and without it.
5. **New data**: check whether github.com/Microhx/krillion-answers still updates daily (our copy is from
   Nov 30). If yes, run the loop daily; if not, replay history only.

Design on val days (Nov 1-10), report on test days (Nov 11-30).

## Where things stood (Nov 30, 2026)

LoRA fine-tuning Qwen2.5-1.5B-Instruct on Krillion answer sheets teaches it to invent answers.
Held-out test: 128 prompts from Nov 11-30, 16 samples + 1 greedy answer per prompt.

| | base | base, "be obscure" | SFT all answers | SFT Deep Cut + 100 only |
|---|---|---|---|---|
| guesses on the sheet | 51% | 46% | 18% | 13% |
| points per valid guess | 24 | 33 | 56 | 69 |
| game points per prompt (first valid of 5) | 22 | 27 | 28 | 22.5 |

Hand audit of 30 misses each: ~11% of base guesses are invented vs ~61% for the high-tier fine-tune.
None of the game-score differences are statistically clear at 128 prompts.

## Next: rejection-sampling fine-tune (~50 min)

Train only on rare answers the model already knows, instead of long-tail answers it doesn't.

1. For each train prompt, sample ~64 answers from the base model (temp 1.0, plain style).
2. Keep samples that match the prompt's sheet (`SheetMatcher`); drop misses.
3. Weight toward high tiers (e.g. keep all Deep Cut/Rare, downsample Plankton/Schooler).
4. LoRA with `configs/lora.yaml`, ~300 iters (val loss plateaued by step 200 last time).
5. Evaluate with `scripts/evaluate.py --name sft_rft --adapter adapters/sft_rft`, compare with `scripts/compare.py`.
6. Audit misses with `scripts/audit_sample.py sft_rft` and hand-label.

Success: game points above the "be obscure" baseline (27) without the valid rate falling below base (~51%).

## After RFT: list-reward GRPO

Full design: [`RL_PLAN.md`](RL_PLAN.md). Offline sheet points as reward, held-out recent prompts, list submission, invalidity penalty, optional Krillion-in-list bonus, then thinking/tools once single-turn GRPO works. Do not init GRPO from raw `sft_high`.

## Later

- Steering vector toward rare answers (mean activation difference, rare vs common answers to the same prompts), scored with the same harness.
- Repeat with Qwen 3B-7B to see whether more knowledge reduces invention.
- Fairer baseline: few-shot prompting so the base model answers tersely (30% of its misses were real answers wrapped in sentences).
- Hot/cold typing assistant using base-model log P(answer | prompt) (Spearman 0.82 with tier in an early probe).

## Reproduce

```bash
uv venv --python 3.12 .venv && . .venv/bin/activate && uv pip install -e . pytest
python scripts/download.py && python scripts/prepare.py
python scripts/evaluate.py --name base_plain
mlx_lm.lora -c configs/lora.yaml --data data/sft/sft_high --adapter-path adapters/sft_high
python scripts/evaluate.py --name sft_high --adapter adapters/sft_high
```

Note: Krillion's free `/api/reveal?date=` endpoint returned 404 as of Nov 30; the dataset comes from
github.com/Microhx/krillion-answers (see its DATA-NOTICE.md).
