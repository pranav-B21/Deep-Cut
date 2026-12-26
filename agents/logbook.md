# Agent logbook

The whole project's logbook, oldest entry first. Format: date, agent, goal, what was done, results,
conclusions, next.

- Entries 001-015 (Nov 30 to Dec 12) are numbered. Entries 011-012 of the knowledge-base work are on branch
  `goal-learn-game`.
- From Dec 12 on, entries are dated and follow [`GOAL.md`](../GOAL.md). The Codex runner appends its handoffs at
  the end of this file.
- Plans and results grouped by training type: [plans/README.md](plans/README.md).

---

## 001 · 2026-11-30 · Cursor agent · First fine-tuning experiment

*Written up after the fact (entry 002) from commit `d464b01`, the logs in `adapters/` and `results/`, and `NEXT_STEPS.md`.*

**Goal:** see whether LoRA fine-tuning a small model on Krillion answer sheets makes it name rarer valid answers.

**Done**
- Data: community dataset (github.com/Microhx/krillion-answers, generated 2026-11-30): 993 prompts,
  2.75M answers, 142 daily games. Krillion's own `/api/reveal?date=` returned 404.
- Splits by date: train 755 prompts (Jul 16-Oct 31), val 61 (Nov 1-10), test 128 (Nov 11-30).
  21 held-out prompts dropped because ≥50% of their sheet repeats a training sheet.
- `SheetMatcher` emulating the game's autocorrect (normalization, plurals, short forms, 1-2 edits); 6 tests.
- Two SFT sets, 48 answers per train prompt: `sft_all` (sampled from the whole sheet) and
  `sft_high` (Deep Cut and Krillion tiers only).
- LoRA on Qwen2.5-1.5B-Instruct via MLX (`configs/lora.yaml`), 1000 iters each, ~40 min per run.
  Val loss dropped from 8.3 to ~3.0 by step 200 and stayed there (sft_high crept up to 3.10 at 1000).
- Eval: 128 test prompts × (16 samples at temp 1.0 + 1 greedy). Game score = points of the first valid
  answer among the first 5 unique samples.
- Hand audit of 30 misses for `base_plain` and `sft_high`.

**Results** (test, 95% bootstrap CI)

| run | valid rate | pts / valid guess | Deep Cut+ share of valid | game pts (5 guesses) | greedy pts |
|---|---|---|---|---|---|
| base_plain | 51% [46, 57] | 24 | 4% | 22.3 [18.6, 26.1] | 12.8 |
| base_obscure (prompted) | 46% [41, 51] | 33 | 8% | 27.1 [22.5, 31.8] | 14.6 |
| sft_all | 18% [15, 21] | 56 | 34% | 27.8 [22.2, 33.7] | 18.5 |
| sft_high | 13% [11, 16] | 69 | 54% | 22.5 [17, 28.6] | 21.5 |

Audit of misses: base_plain I 7 / W 11 / F 9 / A 3; sft_high I 21 / W 7 / A 2. Scaled by miss rate,
about 11% of base guesses are invented vs ~61% for sft_high.

**Conclusions (Cursor's):** fine-tuning on the sheets teaches the 1.5B model the *style* of rare answers
but not the knowledge, so it invents. No game-score gain over the prompted baseline.

**Next (Cursor's):** rejection-sampling fine-tune: train only on rare answers the base model already
produces and that match the sheet. Details in `NEXT_STEPS.md`.

---

## 002 · 2026-12-01 · Claude Code · Review of experiment 001, docs

**Goal:** assess how the model performs against the actual target (One in a Krillion answers) and set up
docs (`CLAUDE.md`, `README.md`, this logbook).

**Done**
- Read all code, configs, logs, summaries and audits; re-ran `scripts/compare.py` and `pytest` (6 pass).
- Measured Krillion-tier hits directly from `results/*.jsonl` and tier composition of the test sheets.

**Findings**
- **Krillion-tier hit rate is effectively zero for every model.** Across 4 runs × 2,048 samples:
  3 Krillion matches total, and one of those is a matcher false positive. No greedy answer from any run
  scored 100.
  - base_plain: "Bubu Chicken" matched "Hulu chicken" (2 edits allowed at 12 chars). False positive.
  - base_obscure: "Miley Cyrus" for MCU actors. Real.
  - sft_high: "Mausoleum of Halicarnassus" for Seven Wonders. Real.
- **Why:** each test prompt has 1-2 Krillion answers out of ~13,350 accepted (0.01%); 96.5% are Deep Cut.
  So 85 points is the practical ceiling for "any obscure valid answer", and 100 requires naming the
  specific answer only one player gave that day. The sheets record past Krillions, which by definition
  other players avoided, so training on them can't teach what will be unique next time.
- The fine-tunes do shift toward Deep Cut (prompts where the first valid guess scored ≥85:
  base_plain 6, base_obscure 14, sft_all 22, sft_high 21 of 128), but they pay for it with a 13-18%
  valid rate, so the game score stays flat.
- Training ran 5× longer than needed: val loss plateaued by step 200 of 1000.
- `sft_high` eval took 739 s vs 63-84 s for the others with the same settings. Not explained; likely
  machine load. Worth watching on the next run.
- `SheetMatcher` allows 2 edits at ≥12 chars, which can accept a different two-word answer
  ("Bubu" → "Hulu"). Likely rare, but it inflates high-tier hits exactly where we look hardest.

**Conclusions**
- No model in this repo one-shots a Krillion. Best realistic target for now: maximize the chance the
  first guess is a *valid* Deep Cut (85 pts). Track that as a metric alongside Krillion hits.
- Cursor's rejection-sampling plan is the right next step: it keeps validity while pushing rarity.

**Next**
1. Add metrics to `evaluate.py`: first-guess Deep-Cut-or-better rate and Krillion hit rate (greedy and any-of-16).
2. Tighten fuzzy matching for multi-word answers (e.g. require the edits to fall in one token) and add a test for "Bubu Chicken".
3. Run the rejection-sampling fine-tune (`NEXT_STEPS.md`) with ~300 iters.
4. Try a larger model (Qwen 7B), since invention looks like a knowledge limit of the 1.5B model.

---

## 003 · 2026-12-01 · Codex · Offline list GRPO implementation

**Goal:** implement phases 0–3 of `RL_PLAN.md` using local answer sheets and MLX.

**Done**

- Added rejection-sampled RFT data generation, strict list reward, list parsing, eval metrics,
  log-probability ranking, a sheet-assisted baseline, and an MLX GRPO LoRA trainer.
- Kept the historical fuzzy matcher for the legacy game metrics. List evaluation and training share
  normalized exact matching, invalid and duplicate penalties, and the optional Krillion bonus.
- Added test coverage for parsing, reward, ranking, and group advantages.

**Results**

- 15 unit tests passed. An Apple GPU smoke run retained 6 train and 19 validation examples,
  completed 2 RFT steps, and made 4 optimizer updates across 6 GRPO groups.
- The saved GRPO adapter reloaded. On 4 validation prompts, `rl_plan_smoke_grpo_val` had mean
  list max 8.75 and strict list validity 37.5%. `rl_plan_smoke_logp_val` scored 30.0 and 16.25%,
  respectively. Both had zero Krillion hits and used different sampling modes and sample counts.

**Conclusions and next steps**

- The smoke run verified data generation, training, checkpoint reload, and scoring. The GRPO
  completion often contained only one guess. Run full RFT and compare the list policies on
  validation before deciding whether to advance to thinking or tools.

---

## 004 · 2026-12-01 to 2026-12-03 · Codex · Full RFT, GRPO, and list-format warm start

**Goal:** measure the RFT and GRPO policies on held-out prompts and address the observed single-answer behavior.

**Training**

- RFT retained 1,598 train and 191 validation examples after 64 draws per prompt. Training retained
  225 Deep Cuts and 8 Krillions. The train and validation rows passed split and exact-match checks.
- The original RFT run failed with a Metal out-of-memory error while native-list evaluation ran
  concurrently. The retry ran alone with batch 8 and four-way accumulation for 300 microbatches
  (75 updates). Validation loss was 0.828 at microbatch 200 and 0.833 at 300. Selected the
  200-microbatch checkpoint, `adapters/sft_rft_valbest`, before downstream evaluation.
- GRPO ran 300 groups of eight on train sheets capped at 500 answers, using the default reward
  and zero Krillion bonus. It completed 258 updates. The other 42 groups had tied rewards.
- The list-format ablation started from the same RFT checkpoint and reused its accepted answers.
  It trained on 364 multi-answer lists with 33 validation lists for 50 optimizer updates.
  It kept up to five distinct answers per prompt, ordered by sheet score.
- Added `--generation-batch-size` and ran the native-list evaluations with a cap of 64 to reduce
  Metal memory use. The final comparisons ran sequentially.

**Validation (61 prompts)**

- `rft_plain_val` reached 56.9% legacy validity and 21.9 first-valid game points. Plain base scored
  52.5% and 19.0. Obscure base scored 44.9% and 29.4.
- Native-list GRPO increased mean list max by 5.19 points vs native-list RFT (paired 95% bootstrap
  interval [3.08, 7.44]), but produced one guess in all 976 completions. Its Deep Cut-or-better
  rate fell from the native base's 2.25% to 1.13%. All three had zero Krillion hits.
- `rft_list_format_val` yielded multiple answers in 974 of 976 completions. With an 80-token
  output cap per submission, list-format RFT scored 55.5 list sum and 32.2 list max. Five obscure
  single-answer calls capped at 16 tokens each scored 40.7 and 29.6, respectively. Paired
  differences were +14.77 [4.28, 25.12] for sum and +2.59 [-3.78, 8.87] for max. The token cap
  holds generation allowance constant. The methods have different prompt-prefill costs.
- On identical obscure samples, ranking by low mean token log probability reduced list sum by
  12.46 points [-24.34, -0.25] and valid answers per list by 0.56 [-0.80, -0.31] vs sample order.
  The sheet-assisted run is a diagnostic that uses revealed answers.
- Sheets with at most 500 answers account for 568/755 train prompts, 11/61 validation prompts,
  and 13/128 test prompts. Size-matched estimates have wide uncertainty.

**Held-out test (128 prompts, configurations fixed using validation)**

| Run | Mean strict list max | Mean strict list sum | Valid unique guesses per list | Deep Cut or better |
| --- | ---: | ---: | ---: | ---: |
| Base, native list | 13.23 | 14.83 | 0.50 | 2.15% |
| RFT, native list | 12.98 | 13.30 | 0.39 | 2.10% |
| GRPO from single-answer RFT | 14.99 | 14.99 | 0.60 | 1.51% |
| Base, obscure, five 16-token calls | 27.34 | 43.67 | 1.44 | 4.69% |
| List-format RFT, one 80-token call | 32.93 | 56.72 | 1.80 | 6.98% |

- Plain RFT achieved 57.5% legacy validity and 26.48 first-valid game points. Against plain
  base, the score difference was +5.82 [1.33, 10.43]. Against obscure base, it was +1.91
  [-3.01, 6.72]. This keeps the validity gain but leaves the obscure game-score comparison open.
- GRPO improved list max vs its native-list RFT start by +2.01 [0.52, 3.61]. It produced exactly
  one guess in 2,047 of 2,048 completions.
- List-format RFT produced multiple answers in 2,039 of 2,048 completions, including one strict
  Krillion hit. Its paired differences vs the 80-token obscure baseline were +5.59 [1.36, 9.79]
  for list max, +13.05 [5.01, 21.02] for list sum, and +0.36 [0.18, 0.53] valid guesses per list.
  Its Deep Cut-or-better difference was +2.29 percentage points [-1.96, 5.91].
- Intervals are paired prompt-level 95% bootstrap intervals. A single 100-point hit gives little
  evidence about the change in Krillion hit rate.

**Conclusions and next steps**

- Use list-format RFT as the warm start for the next GRPO validation experiment. Evaluate it
  against the warm start with the same prompt and token budget. Track multi-answer rate, valid
  guesses per list, and Deep Cut-or-better rate together so a shift toward one common answer is
  visible. Consider reward changes only against validation. Defer thinking and tools until the
  list-trained policy shows a repeatable rarity gain.

---

## 004 · 2026-12-04 · Claude Code · Review of the RL runs; first 7B baseline

**Goal:** review Codex's RL pipeline and its full runs (not logged in 003), then test whether a larger model knows more rare answers.

**Done**
- Read the RFT, list-SFT (`scripts/prepare_list_rft.py`, uncommitted), reward and GRPO code, and every val/test summary.
- Downloaded `mlx-community/Qwen2.5-7B-Instruct-4bit` and ran base evals on val:
  `q7b4_native_list_val`, `q7b4_plain_list_val`, `q7b4_obscure_list_val` (same settings as the 1.5B `base_*_list_val` runs).

**Results: earlier runs (val, 61 prompts)**
- `grpo_native_list_val` (init `sft_rft_valbest`, 300 steps): collapsed to exactly one guess per completion, 0% `<answer>` tags,
  diversity 0.49. List valid 59% (init 33%) by naming common answers (Kim Kardashian, Christmas, shovel); Deep Cut+ 1.1% vs base 2.3%.
  Training reward peaked ~step 150 (0.17) and fell back to 0.06. Causes: init adapter never writes lists; the 0.2 invalid penalty
  makes extra guesses roughly break-even; one prompt per update; no KL. Clipping never triggers (one update per rollout).
- `rft_list_format_val` (`sft_rft_list`) is the best native-list run: list max 32.2 [28.5, 35.8] vs base 13.4; game pts 36.2 vs 29.8 (CIs overlap).
- `rft_plain_test`: valid 57.5% vs base plain 51%; game pts 26.5 vs obscure 24.6 (the same obscure config scored 27.1 in run 001, so ~2.5 pts of run-to-run noise).
- Krillion hits: 0 in every run.

**Results: 7B 4-bit vs 1.5B (val)**

| | 1.5B plain | 7B plain | 1.5B obscure | 7B obscure |
|---|---|---|---|---|
| valid rate | 52% | 72% | 45% | 33% |
| pts / valid guess | 24 | 22 | 37 | 49 |
| Deep Cut share of valid | 1% | 3% | 8% | 20% |
| game pts (5 guesses) | 19.0 | 20.7 | 29.4 | 32.2 [24.8, 40.1] |
| pooled list max | 26.9 | 24.8 | 36.7 | 30.0 |

- 7B knows more (plain valid +20 pts) and, asked to be obscure, gives much rarer valid answers, but invents and drifts more.
  Eyeballed 25 obscure misses: ~5 switch into Chinese mid-answer, several are invented (Vallbudhinyans, Temtemisu), some are
  real but wrong (Manta ray as non-fish) or wrapped in parentheticals/sentences. Not hand-labeled.
- **Bug:** `q7b4_native_list_val` is not interpretable. 7B writes each guess in its own `<answer>…</answer>` block, and
  `parse_final_list` keeps only the last block, so 96% of lists parse to one guess. Native-list eval took 347 s (vs 57 s at 1.5B).

**Conclusions**
- The GRPO result is a failed first run with visible causes, not evidence against RL.
- Model size helps rarity at a validity cost; the 7B obscure-prompt game score is the highest base result so far but within noise.

**Next**
1. Fix `parse_final_list` to collect all `<answer>` blocks; rerun 7B native list.
2. Hand-audit 7B obscure misses; try a terse few-shot prompt or lower temperature to cut language drift.
3. RFT / list SFT on 7B, then GRPO from the list SFT with lower invalid penalty, multi-prompt batches and KL.

---

## 005 · 2026-12-04 · Cursor agent · RL pipeline audit, web research, and `RL_PLAN_Optimized.md`

**Goal:** audit the existing RL pipeline, research multi-turn retrieval RL and GRPO fixes, and draft an optimized end-to-end plan on a new branch.

**Done**
- Audited `krillion/rl.py`, `krillion/reward.py`, `krillion/match.py`, `scripts/grpo_train.py`, `scripts/prepare_rft.py`, `scripts/prepare_list_rft.py`, `adapters/grpo_list/training.jsonl`, and dataset sheet statistics across splits.
- Conducted web research on Krillion scoring mechanics, GRPO failure modes (Dr. GRPO, DAPO, phantom advantages, mode collapse / PCMD, uniqueness-aware RL), search/retrieval RL (Search-R1, R1-Searcher, ZeroSearch), and agentic RL harnesses (`verifiers` + `renderers`, Tinker, VerlTool, SkyRL-Agent, OpenPipe ART).
- Created branch `rl-plan-optimized` and wrote `RL_PLAN_Optimized.md` (now [plans/rl.md](plans/rl.md) and [plans/wiki-tool-agent.md](plans/wiki-tool-agent.md)).

**Key findings**
- **Premise correction:** Krillion tiers are editorially/publisher-assigned, not live player percentages; `One in a Krillion` (100 pts) is a designated satisfying/quirky gem rather than a random 1-player needle, making it learnable via retrieval + editorial-taste reranking.
- **Six bugs in current GRPO:** phantom advantages from `/ std` on all-fail penalty groups; per-sequence `1/|y|` length bias; dead clipping (`ratio ≈ 1`) with batch=1 prompt, no KL, and no grad clip; negative-EV reward math for extra obscure guesses; single-answer warm start + `strict=True` false negatives; and `--sheet-cap 500` discarding large train sheets despite `val` median 2,443 and `test` median 3,870.

**Next**
- Execute `RL_PLAN_Optimized.md` starting with Phase 0–1 (matcher/eval cleanup + fixed Dr. GRPO on `sft_rft_list`) and Phase 2 (local Wikipedia + pageviews/`wordfreq` tool harness ceiling test on `val`).

---

## 006 · 2026-12-04 · Cursor agent · Implemented Phase 0, Phase 1 (Dr. GRPO), and Phase 2 (WikiToolBox + KrillionToolEnv)

**Goal:** implement the matcher/eval fixes (Phase 0), upgraded Dr. GRPO trainer + convex rarity reward (Phase 1), and local Wikipedia + familiarity agent environment (Phase 2) on `rl-plan-optimized`.

**Done**
- **Phase 0 (`krillion/match.py`, `krillion/reward.py`, `scripts/evaluate.py`, `scripts/compare.py`):**
  - Tightened 2-edit multi-word fuzzy matching (`_valid_fuzzy_hit`) so short-word substitutions like `"Bubu Chicken" → "Hulu chicken"` are rejected.
  - Added `mode="semi_strict"` (exact + plural + short forms, no Levenshtein).
  - Added `pairwise_correct_mode_diversity` (`PCMD`), `multi_answer_rate`, `first_guess_deepcut_or_better`, `first_guess_krillion`, and `any_sample_krillion` to `scripts/evaluate.py` and `scripts/compare.py`.
- **Phase 1 (`krillion/rl.py`, `krillion/reward.py`, `scripts/grpo_train.py`):**
  - Added Dr. GRPO (`normalize_std=False`, fixed token denominator `max_tokens`), outcome-based group filtering (`should_update_group`), uniqueness-aware positive advantage reweighting (`1 / f^α`), multi-prompt gradient accumulation (`--prompts-per-step`), global grad norm clipping, and LoRA-weight-swap reference KL (`--kl-coef`, Schulman k3 estimator).
  - Added convex rarity list reward (`reward_mode="convex"`, all `K` slots scored so missing slots pay `invalid_penalty`) and removed default `--sheet-cap` (`0 = no cap`).
- **Phase 2 (`krillion/tools.py`, `krillion/agent_env.py`, `scripts/eval_agent.py`):**
  - Built disk-cached `WikiToolBox` (`wiki_search`, `wiki_list`, `wiki_read`, `check_familiarity` backed by SQLite + Wikipedia API + `wordfreq`).
  - Built trainer-agnostic `KrillionToolEnv` with multi-turn `<tool_call>` parsing, grounded-vs-ungrounded miss tracking, and step cost; plus `scripts/eval_agent.py` (supports both MLX and OpenAI-compatible endpoints).
- **Tests:** 26 unit tests pass (`pytest -q`) + live Wikipedia smoke test verified `Coruro` (85) and `Olinguito` (100) / `Night of the Radishes` (100) fall in the 500–4,000 monthly pageviews "gem sweet spot" while Latin genera (<300 views, Zipf 0) miss common-name sheets.
- **Note:** Did not launch an MLX GPU training job yet because `mlx_lm.lora` is currently running `adapters/q7b4_rft_list` (iter 200/400 as of 12:26; note val loss peaked best at iter 100 `1.046` vs iter 200 `1.281`).

**Next**
1. Once `q7b4_rft_list` finishes (freeing Metal GPU), run Phase 1 Dr. GRPO from `adapters/sft_rft_list` (or `adapters/q7b4_rft_list` iter 100) and evaluate on `val` against `rft_list_format_val`.
2. Run Phase 2 ceiling eval on `val` (`scripts/eval_agent.py`) with a strong model / local Qwen3-4B or Qwen2.5-7B-4bit to measure retrieval headroom before Stage 3 trajectory SFT.

---

## 007 · 2026-12-04 · Claude Code · Parser fix, 7B temperature check, 7B list fine-tune

**Goal:** carry out the next steps from my 004 entry: fix list parsing, reduce 7B language drift, and train a list fine-tune on the 7B model.

**Done**
- `parse_final_list` now joins every `<answer>` block (7B writes one block per guess; the old parser kept only the last). Test updated.
- `q7b4_obscure_t07_val`: 7B obscure prompt at temp 0.7.
- `scripts/prepare_rft.py --style`: sample RFT data with the obscure prompt. 7B 4-bit, 32 samples/prompt, ~85 min →
  `data/sft/q7b4_rft_obscure` (1,589 train rows: deepcut 649, krillion 40, rare 694; the 1.5B plain run had deepcut 225, krillion 8).
  `prepare_list_rft.py` → `data/sft/q7b4_rft_obscure_list` (382 train lists, 34 val).
- LoRA on 7B 4-bit, `configs/lora_7b4_list.yaml` (batch 8, 400 iters, lr 5e-5). Val loss 4.09 → **1.05 at iter 100** → 1.28 / 1.35 / 1.56
  (train 0.03): overfits after iter 100. Evaluated the iter-100 checkpoint (`adapters/q7b4_rft_list_it100`).
- Evals (val, native list, temp 1.0, strict/linear): `q7b4_rft_list_it100_val`, `q7b4_native_list_v2_val` (base rerun with fixed parser).

**Results (val, 61 prompts)**

| | 1.5B base | 1.5B list SFT | 7B base | **7B list SFT** |
|---|---|---|---|---|
| list max | 13.4 | 32.2 | 34.3 | **41.5 [36.5, 46.4]** |
| game pts (first valid of 5) | 29.8 | 36.2 | 33.1 | **44.8 [37.5, 52.1]** |
| greedy pts | 19.4 | 17.2 | 18.9 | **31.9 [24.4, 39.5]** |
| list valid rate | 36% | 52% | 30% | 46% |
| lists with Deep Cut+ | 2.3% | 5.1% | 19.0% | 18.4% |
| answer diversity | 0.84 | 0.58 | 0.78 | 0.65 |

Paired bootstrap, 7B list SFT minus 1.5B list SFT: list max +9.3 [+4.8, +13.8], greedy +14.7 [+7.0, +22.3], game pts +8.6 [0.0, +17.7].
Minus 7B base: list max +7.2 [+3.0, +11.6], game pts +11.7 [+3.4, +20.5], greedy +13.0 [+4.8, +21.9].
- Temp 0.7 on the 7B obscure prompt: valid 37% vs 33%, CJK drift 3.6% → 0.7%, same rarity, lower uniqueness (0.60 vs 0.75), game pts unchanged (32.1).
- The 7B list SFT writes shorter lists (mostly 2–3 guesses) and drifts into Chinese in 2.4% of completions (base 8.6%).
- Krillion hits: still 0.

**Conclusions**
- First result clearly above every earlier model on list max and greedy points. The fine-tune keeps the 7B's rarity
  (Deep Cut rate unchanged) while cutting invalid guesses from 3.4 to 1.6 per list.
- Val only, 61 prompts, checkpoint picked on val loss. Needs a test run before reporting.

**Next**
1. Test-split eval of `q7b4_rft_list_it100` and `q7b4` base list (fresh names).
2. Hand-audit misses of the 7B list SFT.
3. GRPO from `q7b4_rft_list_it100` using the new convex reward / Dr. GRPO code (entry 006).

---

## 008 · 2026-12-04 · Cursor agent · Dr. GRPO from 1.5B list SFT + Wiki agent ceiling (val)

**Goal:** after `q7b4_rft_list` finished, run Phase 1 Dr. GRPO from `adapters/sft_rft_list`, val list eval, Phase 2 Wikipedia agent ceiling on 16 val prompts, and compare to `rft_list_format_val` / `q7b4_rft_list_it100_val`.

**Done**
- Waited for concurrent `q7b4_native_list_v2_val` eval to free Metal.
- **Phase 1 train** `adapters/dr_grpo_list_v1`: `--algo dr_grpo`, 300 prompt groups, `--prompts-per-step 8` → **37 optimizer updates**, **4 skipped** outcome-filter groups; no `--sheet-cap`; `semi_strict` + `convex` reward; init `adapters/sft_rft_list`. Training-rollout means: `list_max` 47.2, `multi_answer_rate` 99.9%, `deepcut_rate` 20.7%.
- **Phase 1 eval** `dr_grpo_list_v1_val` (val, 61 prompts, native list, strict/linear, temp 1.0).
- **Phase 2 eval** `q7b_wiki_agent_val16` (val, 16 prompts, `mlx-community/Qwen2.5-7B-Instruct-4bit` + `adapters/q7b4_rft_list_it100`, live Wikipedia, `semi_strict`).
- `python scripts/compare.py rft_list_format_val q7b4_rft_list_it100_val dr_grpo_list_v1_val`.

**Results (val list eval, key metrics)**

| Run | list_max | game_pts (5) | multi_answer | Deep Cut+ | n_valid_unique | list_pcmd |
|---|---|---|---|---|---|---|
| `rft_list_format_val` (1.5B list SFT) | 32.2 [28.5, 35.8] | 36.2 [29.8, 43] | — | 5.1% | 1.77 | — |
| `q7b4_rft_list_it100_val` | **41.5 [36.5, 46.4]** | **44.8 [37.5, 52.1]** | 100% | **18.4%** | 1.34 | 0.775 |
| `dr_grpo_list_v1_val` | **41.4 [37.2, 45.6]** | 31.1 [24.8, 37.7] | **100%** | 9.5% | **2.48** | **0.837** |

- Dr. GRPO lifted `list_max` to ~7B-list-SFT level (+9.2 vs 1.5B list SFT) without single-guess collapse; `list_sum` 85.6 vs 55.5 (1.5B) / 68.2 (7B). `game_points_5_guesses` lagged (more invalid slots: `n_invalid` 2.5 vs 1.7 on 1.5B list SFT).
- **Phase 2 ceiling:** `mean_tool_calls=0`, `list_max=0` on all 16 episodes. Model often emits `<tool_call>…</tool_call>` in the first assistant turn but the episode scored that string as an ungrounded guess (no tool loop). Harness headroom not measurable until multi-turn tool execution is wired for list-trained checkpoints (Stage 3 trajectory SFT).

**Conclusions**
- Dr. GRPO on 1.5B list SFT is a credible single-turn policy improvement on `list_max` / list breadth; 7B still wins on game score and Deep Cut+ rate. Differences at 61 prompts overlap in bootstrap CIs vs 7B on `list_max`.
- Phase 2 confirms the retrieval stack works in unit tests but **not** with off-the-shelf list LoRA weights — need tool-format SFT or env-side tool-call parsing on turn 1.

**Next**
1. Dr. GRPO from `adapters/q7b4_rft_list_it100` (same trainer settings) and val eval.
2. Fix `KrillionToolEnv` / prompt so first-turn `<tool_call>` triggers execution (or run with a base/instruct model that already follows the tool schema).
3. Stage 3: collect tool trajectories on train, SFT, then re-run `eval_agent` ceiling on full val.
4. Optional: `dr_grpo_list_v1` on `test` (do not tune on test).

---

## 009 · 2026-12-04 · Cursor agent · Agent env tool-loop fix (post entry 008)

**Goal:** fix Phase 2 harness so `q7b_wiki_agent_val16` actually executes Wikipedia tools.

**Root cause**
- Qwen list completions often omit `</tool_call>` (generation stops inside the JSON).
- `parse_tool_calls` required a closing tag, so `calls=[]` and the loop exited with 0 tools.
- `has_submitted_answer` used `parse_final_list` on tool-only turns, treating the raw `<tool_call>…` line as a guess and stopping before tool execution.

**Fix**
- `TOOL_CALL_RE` accepts end-of-string as terminator; light JSON repair for truncated payloads.
- `has_submitted_answer` strips thinking + tool blocks and requires a real `<answer>` block with parsed guesses.
- `eval_agent` default `--max-tokens` 512 → 768.
- Tests cover unclosed `<tool_call>` tags.

**Next**
- Re-run `scripts/eval_agent` as `q7b_wiki_agent_val16_v2` (same settings) to measure retrieval ceiling.

---

## 010 · 2026-12-04 · Cursor agent · Phase 2 agent evals (`q7b_wiki_agent_val16_v2` & `agent_q7b4_base_val16`) + harness fixes

**Goal:** measure the Phase 2 retrieval agent on 16 val prompts with `q7b4_rft_list_it100` and base `Qwen2.5-7B-Instruct-4bit`, diagnose bottlenecks, and fix the remaining tool-loop issues.

**Results (val, limit=16, seed=0, `semi_strict`)**

| Run | Model / Adapter | mean_tool_calls | list_max | Deep Cut+ | first_valid | ungrounded_inv |
|---|---|---|---|---|---|---|
| `q7b_wiki_agent_val16_v2` | 7B-4bit + `q7b4_rft_list_it100` | 1.13 | 39.7 [21.6, 59.1] | **31.3%** (5/16) | 37.5% | 1.56 |
| `agent_q7b4_base_val16` | 7B-4bit base (no adapter) | 3.38 | 3.8 [0.0, 11.3] | 0.0% | 6.3% | **0.06** |

**Diagnostics & fixes landed**
1. **Missing `wiki_list` titles (`krillion/tools.py`):** In `q7b_wiki_agent_val16_v2`, 9/16 `wiki_list` calls guessed nonexistent Wikipedia titles (e.g. `"List of Sci-Fi movies"` instead of `"List of science fiction films"`). Added automatic `wiki_search` fallback + resolution in `WikiToolBox.wiki_list`.
2. **Stray `</think>` parsing (`krillion/prompts.py`):** One episode hit `dup=59` (`reward=-9.15`) because an unmatched `</think>` monologue was parsed as guesses. `parse_final_list` now strips text before stray `</think>`.
3. **Turn-budget exhaustion (`krillion/agent_env.py`):** Base 7B actively explored and verified real entities (`Airfix`, `Catharism`, near-zero hallucination `0.06`), but hit `max_turns=4` mid-tool-call on 10/16 prompts and exited with 0 guesses. Added a final answer-only nudge turn when `max_turns` is reached.

**Next**
1. Re-run `scripts/eval_agent` with the final-turn fix (`q7b4_rft_list_it100` + base 7B or Qwen3-4B/8B) to get clean Phase 2 ceiling numbers.
2. Run Dr. GRPO from `adapters/q7b4_rft_list_it100` (Phase 1 on 7B) and/or begin Stage 3 grounded trajectory harvesting on `train`.

---

## 013 · 2026-12-12 · Claude Code · Review against the restated goal (fine-tune for gems); gem recall and gem probe

**Goal:** the user restated the goal: fine-tune a model (SFT or RL) with a high hit rate on the 100-point gem, not an
API or tool-agent harness. Review all work so far against that. (Entries 011-012 live on branch `goal-learn-game`,
which reframed the goal as a day-by-day knowledge-base player; numbered 013 here to avoid a clash.)

**Done** (read-only on code; CPU only, since a `goal-learn-game` replay job held the GPU)
- Read every logbook entry, both RL plans, the code, and the `goal-learn-game` worktree diff.
- Read the dataset README/DATA-NOTICE and the scoring pages (via fetch). The krillion.game/.games pages are
  tribute clones of krillion.io, so their rules are second-hand: tiers are editorial, one "designated gem" per prompt
  chosen as "a satisfying discovery, not only because it is the rarest word"; unlisted answers go to an AI checker.
- Counted gem hits (semi_strict) in every saved run's outputs (`results/*.jsonl`, 33 runs).
- Gem probe (scratch scripts, not committed): logistic regression on train sheets, gem vs other answers, features =
  wordfreq Zipf, length, capitalization, MiniLM embeddings of answer and prompt×answer. Ranked each val sheet
  (gem + up to 3,000 sampled other answers).

**Results**
- **Gem recall is ~0.** 2 gem guesses in 65,399 across all runs (0.003%); a gem appeared among a prompt's samples
  for 2 of ~2,700 prompt-runs. The bottleneck is generating the gem at all, not ranking.
- **Shallow features don't find gems.** Median gem percentile rank 27-42% (random 50%); gem in top 1% of its sheet
  for 0-3% of val prompts; estimated rank-1 for 0/61. Gem quality looks like world knowledge + humor
  (Chicken Poop skincare, Prancercise, Til Death Do Us Blart, Safety coffin), which needs an LLM judge.
- **Gem labels are finite.** Dec 1+ rows are `source: popularity` with dataset-derived tiers (~92% "krillion"), not
  the game's. Editorial gems exist only Jul 16-Nov 30; test (137 gems) is the only gem-labeled held-out set.
- **Train sheets are partial early on:** median size Jul 58, Aug 69, Sep 255, Oct 589, Nov 3,330. On small sheets a
  real obscure answer scores as invalid, so sheet-based RL reward punishes rarity there (likely part of the
  GRPO-v1 collapse). Train sheets with ≥1,000 answers: 104 prompts, 148 gems.
- Expected-score check: Deep Cut 85 vs gem 100. A 2% gem rate adds ~0.3 pts/prompt; Deep Cut rate dominates score.

**Conclusions**
- The best model is still the 7B list RFT (`q7b4_rft_list_it100`, val only, never run on test).
- RL can't discover gems it never samples; prefer SFT-family methods (RFT, preference tuning) and a bigger base
  model for knowledge. Use RL after gems show up in samples.
- The agent/WikiToolBox track (RL_PLAN_Optimized phases 2-4) conflicts with the restated goal.

**Next**
1. Continuous gem metric on val: score each sheet's answers under the model (gem prompt), report gem rank percentile.
2. Same metric for Qwen2.5-7B vs a larger 4-bit model (e.g. 14B) to test whether knowledge moves gem rank.
3. Gem preference tuning (DPO: gem ≻ Deep Cut on the same sheet, valid ≻ own invented sample), Oct+ sheets.
4. Test-split run of `q7b4_rft_list_it100` as the reported baseline.

---

## 014 · 2026-12-12 · Codex · Autonomous iteration setup

**Goal** — let a local Codex worker inspect results and choose the next verified experiment for the fine-tuning goal in entry 013.

**Done** — added the macOS runner in `scripts/iterate.py`, the research brief in `scripts/iteration_goal.md`, offline tests, and controls in README.md. Each eligible run uses the previous handoff, logbook and validation results. The runner checks power and branch, limits run time and pauses on completion, a blocker or three failed runs.

**Evidence** — the frozen val split contains 62 100-point krillion answers across all 61 prompts. The saved `q7b4_rft_list_it100_val` first-guess gem rate is 0. No new training or test evaluation. The offline suite passed 42 tests including simulated handoff, deadline, power interruption, authentication and failure paths. The generated plist passed `plutil -lint` and the isolated worker waited for AC on battery. Automatic approval review blocked a live Codex CLI check over project data. This entry records offline verification only.

**Next** — after activation, build a reproducible validation gem-rank probe for cached models. Track actual generated gem hits and validity separately from ranking.

---

## 015 · 2026-12-12 · Codex · Isolate experimental ideas

**Goal** — keep each new idea on a separate local Git branch and worktree. Never push.

**Done** — the runner reuses the assigned worktree for unfinished work and creates a fresh `codex/krillion-*` branch for the next idea. It carries forward the logbook, points the worker to the prior experiment, and disables Git transport in its environment. New code and outputs stay in the experiment worktree for local review.

**Evidence** — 43 tests passed. Temporary Git repositories verified branch separation, continuation, local import resolution, and blocked Git transport. All 28 original project tests also passed inside an isolated test worktree. No research run or push occurred.

**Next** — the first research task remains the validation gem-rank probe from entry 013.

---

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
protocol. See entries 013-015 above for the data audit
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

## 2026-12-13 · Claude Code · Plans for three untried directions; plans index by status

Docs only, no runs.

- Wrote three plans for what has never been tried: [plans/bigger-models.md](plans/bigger-models.md) (RFT on Qwen3-14B
  or Qwen3-30B-A3B once the feasibility gate passes), [plans/steering-vector.md](plans/steering-vector.md) (probe,
  then activation steering toward gems; idea note [ideas/steering-vector.md](ideas/steering-vector.md)) and
  [plans/reasoning-traces.md](plans/reasoning-traces.md) (`GOAL.md` item 5, extending
  [ideas/reasoning.md](ideas/reasoning.md)). Each has a hypothesis, expected effect, cost, method and decision rules
  set before running.
- Regrouped [plans/README.md](plans/README.md) by status: in progress, pending, paused or stopped, done exploring,
  not started, plus loose ends from the logbook.
- Found while checking: the Qwen3-30B-A3B download was still incomplete at 13:15 (17.2 GB total). No full-size 7B
  RFT trained only on dev-train prompts exists, and every pending track needs one as a control.

## 2026-12-13 · Claude Code (`krillion experiments` session) · Size comparison started, 7B Dr. GRPO on hold, feasibility gate

**1.5B vs 7B after `sft_high`** · [ideas/sft-high-scale.md](ideas/sft-high-scale.md) · branch `sft-high-scale`

Repeats run 001's high-tier SFT on a fresh 1.5B and on the 7B-4bit, both trained on the 657 dev-train prompts
(`data/sft/sft_high_dev657`), and compares invention on the 84 dev prompts. Hypothesis, prediction and decision rule
were recorded before running.
- `adapters/q15_sft_high_dev657` trained (12:53-13:55): train loss 2.59 → 1.89, dev loss 2.78 at step 200 and 2.86
  at step 1,000.
- `scale_q15_base_dev`: valid 44.9% [38.0, 52.1], 21.7 pts per valid guess, Deep Cut+ 4.0% of valid, game pts
  21.3 [16.4, 26.6]. Close to run 001's `base_plain` on test (51%, 24, 4%, 22.3).
- Failures: the first launch (12:38) lost its worktree to the repo cleanup after ~2 min. Later the pipeline exited
  silently twice because `gpu_guard.sh` returned a failing status when the GPU was free on the first check; fixed.
  Training also slowed ~45% while another session's Qwen3-14B eval shared the GPU.
- Paused by the human at 14:57. The remaining 5 evals and the 7B training (~4.5 h) are scheduled for 23:00.

**Next** Label 6 × 30 audits after the overnight run and apply the decision rule.

**7B Dr. GRPO** · [ideas/grpo-7b.md](ideas/grpo-7b.md) · branch `grpo-7b`

Set up with the 1.5B run's exact trainer settings from `q7b4_rft_list_it100`, then put on hold by the human before
it started: it is deferred to the runner under `GOAL.md`'s RL gate (gem_recall@32 ≥ 10% on train). Not run.

**`GOAL.md` change (human decision)** Agenda item 2 became a feasibility gate: measure bigger cached base models'
gem recall and rank on dev against the 7B (`q7b_base_gem_dev84`: gem_recall@32 1.2%; gem-rank recall@10 3.6%).
Pass at gem_recall@32 ≥ 5% or gem-rank recall@10 ≥ 15% with the paired CI excluding 0. Items 3-6 wait for it, and
the runner stops and reports the table either way. Also added: no more runner infrastructure work.
`scripts/iteration_goal.md` was updated to match and copied into the runner's state folder.

**What the Dec 13 consolidation lost** The runner's two branches had no commits of their own, so only copied files
survived. Kept: every ledger run's summary, the core M0 and DPO tools, `adapters/m0_clean_pilot_01`, the runner's
idea note. Lost: per-sample outputs (`.jsonl`) for all 13 ledger runs; the 40-miss invention exports
`k62_hist84.invention.jsonl` and `k63_hist61.invention.jsonl` (needed for the M0 invention guardrail; regenerate
with the test baseline); and runner scripts not carried over (`m0_sample.py`, which produced `k63_hist61`,
`dev_invention.py`, `historical_overlap.py`, and the k65-k69 restart/transaction rehearsal tools). The runner's own
"Next" line still points at `k69_live4` files that no longer exist. No backup exists.

## 2026-12-14 · Claude Code (`krillion experiments` session) · Size comparison results (before the invention audit)

[ideas/sft-high-scale.md](ideas/sft-high-scale.md) · branch `sft-high-scale`

**Evidence** The overnight run finished at 02:03 with no errors. `adapters/q7b4_sft_high_dev657` trained in ~3 h
(train loss 1.60; dev loss lowest 2.56 at step 400, 2.65 at 1,000). Dev, 84 prompts × 16 samples at temp 1.0,
plain prompt, `semi_strict`:

| Run | Valid | Pts per valid guess | Deep Cut+ share of valid | Game pts |
|---|---|---|---|---|
| `scale_q15_base_dev` | 44.9% [38.0, 52.1] | 21.7 | 4.0% | 21.3 [16.4, 26.6] |
| `scale_q15_sft_high_dev` | 8.5% [6.1, 11.3] | 61.5 | 43.0% | 21.5 [14.6, 29.6] |
| `scale_q7b4_base_dev` | 61.2% [52.9, 69.6] | 20.2 | 2.8% | 18.5 [14.3, 23.3] |
| `scale_q7b4_sft_high_dev` | 15.3% [11.8, 19.4] | 66.9 | 50.5% | 34.3 [26.5, 42.5] |

Against other dev runs, per sampled first answer: the 7B fine-tune is valid 15.3% and Deep Cut+ 7.7%. The 7B list RFT
(`k62_hist84`, inflated by training on dev prompts) is 59.6% and 26.6%. Untouched 7B, Qwen3-14B and Qwen3-30B-A3B
with the gem prompt are 41-48% and 3-7%. The new Qwen3-30B DPO run (`dpo_q30b_gem_v1_dev84`) is 15.8% and 9.1%. No
model has the gem in any sample on more than 2 of 84 prompts. Decoding differs between these runs, so only large gaps
count.

**Conclusion so far** Size doesn't prevent the validity collapse after high-tier SFT: the 7B keeps more (15% vs
8.5%) but loses three quarters of its valid answers. The rarity it gains per valid answer is offset by the loss of
valid answers, so its Deep Cut+ rate per answer is no better than prompting untouched models. The DPO run on the 30B
collapsed the same way. The decision rule is on invented answers, which needs the audit: small dev sheets miss many
real answers.

**Next** Hand-label the 6 × 30 audits and apply the decision rule.

## 2026-12-14 · Claude Code · Zoom-out review: obvious checks and a frontier ceiling

Checks, all re-run from raw data and saved outputs:
- **Gem rank measures string length.** Ranking each dev sheet by "shorter string is likelier" gives a median gem
  percentile of 34.8%, the same as untouched Qwen2.5-7B (34.6%) and Qwen3-14B (32.7%). Gems are shorter than other
  answers (median 10 vs 13 characters). The feasibility gate built on this metric measured nothing about knowledge.
- **Two eval scripts, two matchers.** `evaluate.py` scores first answers with fuzzy matching whatever `--match-mode`
  says; `dev_control.py` uses `semi_strict`. Fuzzy accepts inventions ("Murexography" → "Museography"). 7B `sft_high`
  Deep Cut+ falls from 7.7% to 5.4% and validity from 15.3% to 12.6% under `semi_strict`.
- **Matcher sanity:** every val/test gem maps to the gem tier (199/199), every sampled sheet answer matches itself
  (37,204/37,204), random-letter strings are accepted 0/9,450 times (`semi_strict`).
- **Splits are clean:** no dev/val/test prompt text repeats a train prompt; no held-out gem appears on a train sheet.
- **Validity depends on sheet size:** untouched 7B is valid 53% on dev sheets under 500 answers and 70% above 5,000.
- **Frontier ceiling** (`ceiling_frontier_dev84`): a fresh Claude Opus 5.5 subagent, no tools, one answer per dev
  prompt from memory (its training predates these sheets): valid 91.7%, Deep Cut+ 36.9%, **gems 5/84 (6.0%)**,
  63.7 points per prompt. Six of its seven misses look like real answers the sheet spells differently. Every 7B run:
  gem@1 ≈ 0.1%. So the 5% gem target is about frontier level, and the gap is knowledge, not the game being a lottery.

Next: the human decides the target (Deep Cut on first answer vs gem) and the simplification; see the review message.

## 2026-12-15 · Claude Code · How each training type worked

Added a "How the training worked" section to the plans for [SFT](plans/sft.md#how-the-training-worked),
[RFT](plans/rejection-sampling.md#how-the-training-worked),
[preference tuning](plans/preference-tuning.md#how-the-training-worked) and [RL](plans/rl.md#how-the-training-worked),
and short versions to the idea notes `sft-high-scale`, `gem-preferences`, `grpo-7b` and `rejection-sampling`. Written
from the code and the saved adapter configs, not from earlier docs. No runs.

Findings from reading the code:
- `grpo_train.py` takes one update per batch of rollouts (`--updates-per-batch 1`), so the probability ratio is 1
  at every update and the PPO clip never activates. Both RL runs were REINFORCE with a group-mean baseline and KL.
- `dpo_q30b_gem_v1` adapted attention and `mlp.gate`, which in Qwen3-30B-A3B is the expert router. The experts
  themselves were not trained. Its batch size wasn't saved.
- `plans/preference-tuning.md` still says "No eval yet"; the 30B DPO dev results are in `results/LEDGER.jsonl`.

## 2026-12-17 · Claude Code · One reference doc for Krillion's rules

Docs only, no runs. Branch `krillion-rules`.

- New [krillion-game.md](krillion-game.md): the game's rules, tiers, how sheets and gems are made, matching, and
  dataset facts. Each claim is labeled Official, Secondhand, Measured or Assumption, with sources. Other docs now
  link there instead of restating rules.
- Web research (Wikipedia, a PC Guide article relaying the developer's Reddit Q&A, fan sites): tiers are set
  before play, many from "familiarity databases" of how often a word appears in writing, the rest with LLM help and
  manual review. Big sheets are compiled with LLM help, which fits the real-but-missing answers in our audits. The
  gem is hand-picked for "fun factor". All secondhand; the Reddit thread couldn't be fetched.
- Measured on the local raw data: 965 official daily prompts (Jul 16-Nov 30), 1,163 gems; 734 prompts have 1 gem,
  213 have 2, 1 has 3, 17 have none. The local copy has no December rows and no `source` field.
- Fixed `CLAUDE.md`'s "tiers come from how many players gave the answer" to match `GOAL.md`. `GOAL.md` itself is
  unchanged (human-edited only); it doesn't link to the new doc yet.

**Next** Check whether `wordfreq` Zipf scores predict tier on train sheets (CPU only). If they do, they could
label answers on small sheets where absence means unknown.

## 2026-12-17 · Claude Code (subagent) · [Word frequency vs tier](ideas/wordfreq-tier.md)

CPU only, train sheets only. `phrase_zipf` separates Deep Cut + gem from lower tiers with AUC 0.72 pooled
[0.70, 0.74] and 0.70 within prompts; a small grouped-CV logistic model on Zipf variants reaches 0.79. Far from the
>0.9 a mechanical familiarity rule would give, so wordfreq is not the game's familiarity database. It matters little
anyway: 92.6% of answers on ≥1,000-answer sheets are Deep Cut or gem, and 82% of even common-word answers are Deep
Cuts. **Conclusion:** for training data the bottleneck is validity, not tier. A verified-real off-sheet answer can
be treated as ~85 (Zipf ≤ 2.0: precision 0.97 for Deep Cut) or ~81 otherwise. Zipf must never replace an
existence check, since invented strings also score Zipf 0. Side finding: `phrase_zipf` strips accented letters
("Mbappé" → "mbapp"), affecting 3.3% of train answers.

## 2026-12-17 · Claude Code (subagent) · [Gem rank vs length](ideas/gem-rank-length.md)

CPU only. Rebuilt every run's exact gem-rank candidate sets (counts match the summaries) and compared against
prompt-blind rankers (character length 34.4%, token count, a string-feature model, word rarity). Untouched 7B, 14B
and 30B do not beat a length ranker (all paired CIs cross 0). **`dpo_q30b_gem_v1` does:** median 14.2% vs length
−20.2 points [−36.1, −8.6], vs string features −15.4 [−28.8, −5.0], and its gain over the 30B base holds on
prompts where the gem is long (23% vs 38%). The Dec 14 conclusion "the gate measured nothing but length" holds for
base models, not for the DPO adapter. Open: whether DPO learned prompt-specific knowledge or a general "gem-looking
string" prior. Next: length-banded metric `gem_rank_lm` plus a shuffled-prompt control on the GPU (~45-60 min for
the 30B pair).

## 2026-12-17 · Claude Code · [sft_high size comparison](ideas/sft-high-scale.md): audit and decision

180 misses hand-labeled by two subagents (Wikipedia checks for uncertain items), 20 spot-checked (19 agreed).
Invented share of guesses: 1.5B base 12.9%, 1.5B `sft_high` **54.9% [38.6, 69.6]**; 7B base 12.9%, 7B `sft_high`
**53.6% [38.5, 66.1]**. Pre-set rule: within ~10 points → **size doesn't fix it**. Training on sheet answers the model
doesn't know teaches invention at 1.5B and 7B alike; only 10-13% of the fine-tunes' misses are real answers missing
from the sheet. Direction closed; RFT on the model's own answers stays the path. This answers the opening question
in `agents/intent.md`.
## 2026-12-17 · Claude Code · [Clean 7B list-RFT control](ideas/rft-clean657.md) · branch `rft-clean657`

Started. The champion's recipe trained only on dev-train prompts (315 lists, 24 held out for monitoring), checkpoints
100 and 200 evaluated on dev against `k61_base84`. Hypothesis, expected effect and decision rule are in the idea
note. Running alongside CPU-only Wave 1 work (audit labels, gem-rank length check, wordfreq-vs-tier, docs).

### 2026-12-17 · Result · clean 7B list-RFT control

`rft_clean657_it100_dev84` vs `k61_base84` on dev: valid@1 46.4% vs 38.3% (**+8.1 [0.7, 15.6]**), Deep Cut+@1 10.2% vs
5.8% (**+4.3 [0.6, 8.5]**), gem@1 ~0. Step 200 overfits (valid −1.9, CI crosses 0). The champion's recipe transfers to
clean prompts. `adapters/rft_clean657_it100` is the Wave 2 control. 40-miss invention audit next.
Audit (40 misses): invented 5.4% of guesses [2.1, 12.4], W 25.5%, real-and-fits 22.8%. No invention collapse;
the main error is real answers that break the prompt's constraint.
## 2026-12-17 · Claude Code · Length-banded gem rank with a shuffled-prompt control · branch `gem-rank-lm`

Follows [gem-rank-length](ideas/gem-rank-length.md). **Hypothesis:** `dpo_q30b_gem_v1`'s gem-rank gain is
prompt-specific knowledge, not a learned "gem-looking string" prior. **Test:** score the 30B base and DPO on the same
dev candidate sets, matched and with each prompt's candidates scored under another dev prompt (fixed derangement);
`gem_rank_lm` compares each gem only with distractors of similar length (±2 chars; exact-token variant too).
**Expected:** if knowledge, DPO's matched-minus-shuffled gain is negative with a CI excluding 0 and larger than
base's; if only a prior, DPO beats base equally with and without the right prompt. **Cost:** ~45-60 min GPU after the
RFT control finishes. Reproduction check: matched runs should equal the old rank84 rows.

### 2026-12-17 · Result · length-banded gem rank, 30B base vs DPO, matched vs shuffled prompts

Runs `dpo_q30b_gem_v1_lm84`, `_lm84_shuf`, `q30b_base_lm84`, `_lm84_shuf` (12:36-12:56) and comparisons
`prompt_gain_dpo_q30b_lm84`, `prompt_gain_q30b_base_lm84`, `dpo_vs_base_q30b_lm84`, `prompt_gain_did_q30b_lm84`.
Matched runs reproduce the old rank84 rows (paired delta 0.0 and +0.8 points, CIs across 0).

`gem_rank_lm` = gem's percentile among distractors within ±2 characters (50% = chance), dev, 84 prompts, mean over
prompts [95% CI]:

| | matched prompt | shuffled prompt | prompt gain (matched − shuffled) |
|---|---|---|---|
| 30B base | 37.8% [31.2, 44.2] | 39.3% [33.2, 45.5] | −1.5 [−9.6, 6.9] |
| 30B DPO | **24.6% [19.2, 30.0]** | 36.6% [30.4, 42.6] | **−12.0 [−20.0, −4.2]** |

DPO vs base (matched): −13.2 [−18.0, −9.0]. Difference in prompt gains (DPO − base): −10.5 [−17.4, −4.1]. The
exact-token band gives the same picture (DPO prompt gain −9.0 [−16.9, −1.4]). Medians point the same way with wider
CIs.

**Conclusion** The untouched 30B ranks gems above chance only through prompt-blind string features: giving it the
wrong prompt barely changes the ranking. DPO on dev-train gem pairs taught a mostly **prompt-specific** preference
that transfers to unseen dev gems, with length controlled: most of its gain disappears under the wrong prompt. So
preference training can teach gem taste in ranking. It did not show up in generation (gem_recall@32 2/84, validity
42% → 16%), so the next question is how to keep the ranking gain without the validity collapse.

## 2026-12-17 · Claude Code · Wave 2 E: [Deep-Cut-first RFT round 2](ideas/rft-dc-first.md) · branch `rft-dc-first`
## 2026-12-17 · Claude Code · Wave 2 F: [DPO from the control, validity plus gem taste](ideas/dpo-valid-gem.md) · branch `dpo-valid-gem`

Started after Checkpoint 1 (the human approved E and F). Hypothesis, expected effect, method and decision rule are
in the idea note. Shared pool: the control's own lists on the 657 dev-train prompts (branch `wave2-pool`).

### 2026-12-17 · Result · Wave 2 E

`rft_dc_first_it100_dev84` vs the control: valid@1 +5.4 [1.0, 10.0], Deep Cut+@1 −0.6 [−4.1, 2.3]; invented 7.2% of
guesses (control 5.4%). Not adopted (rule needs Deep Cut+@1). Round 2 RFT made the first answer safer, not rarer.
### 2026-12-17 · Result · Wave 2 F

`dpo_valid_gem_v1_dev84` vs the control: valid@1 −29.8 [−37.0, −22.7], Deep Cut+@1 −0.2 [−3.9, 3.4]; invented 35.4% of
guesses (control 5.4%). Gem rank (list) better by 5.8 points but not prompt-specific. Rejected: preference pairs
that favor rarer answers (70% of pairs) taught invention, as SFT on rare answers did.
## 2026-12-17 · Claude Code · M0 test baseline prepared (not run) · branch `m0-test`

`dev_control.py --split test` now exists behind `GOAL.md`'s lock: it refuses before 2026-12-19 17:40:22 PT, needs
`--test-reason`, forbids `--limit` and `--against`, and appends to the new `results/TEST_LEDGER.md`.
`scripts/run_m0_test.sh` evaluates the champion `q7b4_rft_list_it100` once on the 128 test prompts (list, temp 0.7,
32 samples, `semi_strict`, the val protocol of `k63_hist61`), which also writes the 40 misses for the invention audit
that replaces the lost `k63_hist61` labels. Run it after the unlock.

## 2026-12-18 · Claude Code · [RFT led by rarely sampled Deep Cuts](ideas/rft-rare-dc.md) + decoding check · branch `rft-rare-dc`

Started (human approved). Hypothesis and rule in the idea note. Also a decoding check with no training: the control
and E (`rft_dc_first_it100`) at greedy (1 sample) and temp 1.0 (32 samples) on dev, paired against the control's
temp-0.7 run. **Question:** does Deep Cut+@1 or validity move with decoding alone (`GOAL.md` lets the deployment pick
its decoding settings)? Expected: greedy raises validity and lowers Deep Cut+; temp 1.0 the reverse.

### 2026-12-18 · Result: rare-DC RFT not adopted; greedy decoding is a large free validity gain

`rft_rare_dc` it100/it200: Deep Cut+@1 +0.3 / +1.3 vs the control (CIs include 0); not adopted. Decoding check: E
(`rft_dc_first_it100`) at greedy gets valid@1 63.1% (+16.7 [+8.4, +25.1] vs the control at temp 0.7) and Deep
Cut+@1 13.1% (+2.9, n.s.); temp 1.0 lowers both. Details and next steps in [ideas/rft-rare-dc.md](ideas/rft-rare-dc.md).

## 2026-12-25 · Claude Code · [Daily held-out tracking](ideas/daily-tracking.md) · branch `claude/project-thread-qv24wj`

Goal (the human asked): test the current model on each new day's prompts to follow improvement. Added
`scripts/daily.py`, `krillion/daily.py`, `configs/daily.json` and tests. This is new tooling at the human's request,
despite `GOAL.md`'s no-infrastructure rule.

**Findings** on the dataset snapshot of Dec 18 (still the newest on Dec 25): Dec 1-18 has 126 prompts with player
submissions and no official sheets; 3 were captured with under 1,000 submissions and 12 overlap a training sheet by at
least 50%, leaving 111. From the greedy dev runs, one 7-prompt day gives about ±36 points on validity, and a 10-point
paired gain needs about 200 prompts.

**Checks** 135 tests pass. The full script ran on Dec 18 with a tiny random Qwen2 model on CPU (a rerun added nothing),
and known answers scored as expected over all 111 prompts (most common answer: found 100%, uncommon 0%; rarest: 100%,
99.1%). **Not run with the 7B or any adapter**: they aren't in the cloud session.

**Next** Run `python scripts/daily.py` on the Mac, which answers all 111 prompts for the three tracked models, then
schedule it.

### 2026-12-24 · Result · first daily run, with spelling matches checked by hand

The human ran `scripts/daily.py` on the Mac: 111 prompts, Dec 1-18, three models, greedy. Hand-checked all 144 distinct
misses; 32 were the sheet's answer in other words and now count (`data/daily_reviews.json`). uncommon@1: 7B 23.4%,
champion 25.2%, `rft_dc_first` 36.0% (+12.6 [+0.0, +23.8] vs the 7B, borderline), average player submission 36.9%.
found@1: 61.3%, 69.4%, 63.1%. The other misses are labeled too: 22 of `rft_dc_first`'s 41 break the prompt and 4 are
invented. Details and limits in [ideas/daily-tracking.md](ideas/daily-tracking.md). **Next:** more
days, and training on following the prompt's rules. Also added: `results/daily/view.html`, `--review` and an hourly launchd
check (`scripts/daily_schedule.py`, not yet tried on a Mac).

## 2026-12-25 · Claude Code · [Pick the best answer](plans/pick-best-answer.md), master plan · branch `claude/project-thread-8tpdod`

The human asked for a model that weighs several candidates, submits the rarest one that fits, and learns from misses.
Rescoring the saved daily lists (111 prompts, Dec 1-18, diagnosis only): `rft_dc_first` is uncommon and accepted on
36.0% of first answers, 50.5% at its first accepted answer, and 65.8% with a perfect choice from its own 5. **Conclusion:**
the model often lists a better answer than it submits, so choosing is worth training. No model was run. **Next:**
repeat on dev with an untrained think-then-pick prompt, and study which signals predict acceptance and rarity.

**Update, same day.** The signal-study thread found that a first version was already trained on Dec 18 (`pick_v1`,
uncommitted on the Mac): list-3-then-pick was -0.2 [-2.4, 1.8] on Deep Cut+@1 against answering directly, and only 15.4% of
its lists held a Deep Cut. The plan now asks first whether wider lists hold more Deep Cuts.

## 2026-12-25 · Claude Code · [What predicts accepted and rare answers](ideas/choice-signals.md) · branch `claude/project-thread-z0e1k9`

Piece 2 of the pick-best-answer plan. **Question:** among the model's own candidates, do sample frequency, list position
or word frequency predict acceptance and tier well enough to label training examples? CPU only, 657 dev-train prompts,
16 saved lists each. **Hypothesis:** frequency predicts acceptance, word frequency predicts tier.

**Result** (`choice_signals_*`, `choice_followup`) Both hold, weakly. On the 340 prompts the sampled adapter never trained
on, answers seen in 1 of 16 lists are accepted 16% of the time and in 4-7 lists 58%. Picking the lowest-Zipf answer seen
in at least 4 lists beats the first answer by +15.0 [12.8, 17.2] points of acceptance but only +2.1 [0.9, 3.4] of Deep
Cut+@1. After a miss, the most repeated remaining answer is the best next guess (+9.5 [8.0, 11.1] accepted). Only 18% of
unseen prompts have a Deep Cut among 3 candidates, 36% among 8.

**Also recorded** `pick_v1` (Dec 18, uncommitted): a trained list-then-pick adapter got Deep Cut+@1 −0.2 [−2.4, 1.8]
against a matched direct-answer control on dev. Its picks are accepted less often than a random item from its own list.

**Caveats** Half the pool's prompts were in the adapter's training data, which inflates every signal; results use the
rest. Only 24 unseen prompts have sheets of 1,000+ answers. Off-sheet labels are 13-36% wrong by agent audit.

**Next** Test whether one generation can list 8 or more distinct candidates; run the already built `fit_v1`; test P(True).

**Inventory** Eight Dec 18 experiments were only on the Mac. Finished: distillation from Opus (no Deep Cut+@1 gain, wider
coverage), `pick_v1`, and a min-p grid. Five were never trained or scored: [table](ideas/dec18-local-experiments.md).

## 2026-12-25 · Claude Code · [List size and think-then-pick on dev](ideas/pick-best-coverage.md) · branch `claude/project-thread-sk9h60`

Hypothesis, method and gate are in the idea note. Added the `think` prompt and `parse_think`, `scripts/pick_best.py` and
`scripts/run_pick_best.sh`. **Checks:** 150 tests pass, and the script ran end to end on 4 prompts with a tiny random model.
**Not run with the 7B or any adapter.** From committed samples, 8 independent `rft_dc_first` answers include a Deep Cut on 34.3% of
dev prompts and 16 on 46.5%. **Next:** run it on the Mac.

### 2026-12-25 · Result · list size and think-then-pick on dev (piece 1)

**The gate passes; the untrained prompt doesn't choose better.** 84 dev prompts, greedy, three models, six settings
(`results/pick_best/REPORT.md`). For `rft_dc_first` the best of 8 listed answers is a Deep Cut or better on 31.0% of prompts against
13.1% for its list-of-5 first answer (+17.9 [9.5, 26.2]). Going to 16 adds +2.4 [-2.4, 7.1], within noise. A random pick
from the list gets about 8%. Think-then-pick scored -3.6 [-10.7, 3.6] on Deep Cut+@1 against the list of 5, and its written rule
check barely separates accepted from rejected candidates. `distill_a_it100` adds no coverage within one list. No miss audit
was done. **Next:** a subcategory prompt at sizes 8 and 16 on `rft_dc_first`, then the plan's training pieces with 8 candidates.

### 2026-12-25 · Result · subcategory prompt not adopted

`rft_dc_first`, one subcategory per answer, dev: best `deepcut+` -1.2 [-6.0, 3.6] at size 8 and -2.4 [-9.5, 4.8] at 16 against
plain lists. The adapter ignored the instruction on all but one prompt, so the idea itself is untested. **Next:** plain lists of
8 from `rft_dc_first` as the candidates for the plan's training pieces.

## 2026-12-25 · Claude Code · [Pick from its own list of 8](ideas/pick-from-list.md) · branch `claude/project-thread-ivpseu`

Pieces 3 and 4 of the pick-best-answer plan. Hypothesis, method and decision rule are in the idea note, written before any
training. Added `scripts/prepare_pick.py` (halves, then matched Direct and Pick examples from lists on unseen prompts),
`scripts/score_pick.py` (gate 4), `scripts/run_pick8.sh`, the `pick` prompt, and list-size and key options in `sample_pool.py`.
**Checks:** tests pass, and the runner completed at smoke size with a tiny random model on made-up sheets. **Not run with the 7B.**
**Next:** smoke, then the full run on the Mac, about 3 hours of GPU time.

## 2026-12-26 · Claude Code · [Culture-specialized models](ideas/culture-specialists.md) · not adopted

The human's idea: answers from outside the US score better, so specialize a model in one culture (Hindu, Indian, Bangalore).
**The lean is real in the official tiers:** 21% of US cities over 100,000 people are Deep Cuts against 62% of Asian cities over 1 million.
**It doesn't transfer to our models.** On 253 dev-train prompts the untouched 7B's India persona changed points per first answer by -4.0 [-8.3, 0.3], and a
1.5B pilot trained on verified India answers scored -4.8 [-8.3, -1.5] against a matched normal arm on dev. A 70-year-old persona looked good on dev
(+7.7) and reversed on the repeat (-3.9). Runs: `results/culture/`. **Next:** the same persona test on a larger model before any training.

## 2026-12-26 · Claude Code · Vista setup · branch `vista`

The project now runs on TACC Vista (GH200) with the same MLX code, adapters and 4-bit weights as the Mac ([vista/](../vista/README.md)).
**Check against the Mac:** `rft_dc_first` greedy on dev matches `dcfirst_greedy_dev84` on all 84 prompts (accepted 63.1%, Deep Cut+
13.1%), and 30 of 31 saved outputs are word for word the same. Validation loss before training is 4.222, against 4.219. Ten training
steps lowered the loss. **Not measured:** speed on a GPU with no other job. **Next:** the Direct and Pick arms of `pick8`.

## 2026-12-26 · Claude Code · [Daily tracking](ideas/daily-tracking.md): fuller player counts from Dec 15

The human chose to switch the daily test to shosamane/krillion-responses from Dec 15 on; Dec 1-14 stays on krillion-answers, which stopped at
Dec 18. Same 111 prompts and saved answers, rescored: uncommon@1 24.3 (7B), 27.0 (champion), 37.8 (`rft_dc_first`), whose gain over the
7B is +13.5 [+0.9, +24.1], still borderline. No model was run. **Correction:** the game did not stop having official answers after Nov 30, only our
dataset did. **Next:** 34 newly scorable prompts (Dec 17 and 19-23) get answered by the next run on the Mac.
