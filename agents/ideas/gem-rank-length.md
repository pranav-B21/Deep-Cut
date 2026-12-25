# Gem rank vs length and other prompt-blind baselines (Dec 17, CPU only)

Wave 1 check from `agents/next_steps.md`. Subagent report, reviewed by Claude Code. Analysis scripts were scratch files, not committed.


2026-12-17. CPU only. No model was loaded, no repo files were changed, and nothing was committed.

## Verdict

- **Base models, and the 7B adapters: no length-controlled win.** On dev, untouched Qwen2.5-7B, Qwen3-14B and Qwen3-30B-A3B, plus the 7B list-format runs (k60, k62), are all within noise of the "shorter string is likelier" ranker scored on the exact same candidate sets. Every paired CI on the median crosses 0. They also don't beat a prompt-free word-rarity ranker (wordfreq Zipf, rarer first: 29.6%). All they show is that they are not worse than trivial rankers. They show no prompt knowledge.
- **`dpo_q30b_gem_v1`: the jump is not "gems are short".** It beats every prompt-free baseline with a paired CI that excludes 0:
  - character length: −20.2 pts
  - token length: −27.7
  - a length→gem-rate table learned on train: −26.7
  - a logistic surface-feature model learned on the 657 DPO training prompts: −15.4
  - word rarity: −15.5

  Its gain over its own base is spread evenly across length strata. On prompts where the gem is *longer* than most distractors, it puts the gem at a median 23% (base 38%, random 50%). A model that had learned "gems are short" would have lost ground there.
- **What this does not prove: prompt-specific knowledge.** DPO could have learned a richer, prompt-independent prior about what gem strings look like (rarity plus style beyond the features I tested). The saved summaries hold only per-prompt percentiles, not per-answer scores, so I couldn't run a within-length-band ranking or a shuffled-prompt control. Both need one GPU re-score (spec below). Also: this is one run on 84 dev prompts with no val confirmation, and gem rank is a ranking metric. The summaries don't say whether gem@1 moved.

## What the saved summaries contain

`results/*rank*.summary.json` and the k60/k62/k63 summaries hold `by_prompt`. For each prompt that is the best gem's `percentile`, `mrr`, `recall@10` and `recall@100`, plus `norm_*` for the gem-style runs. **No per-answer scores were saved.** So I can only stratify by length per prompt, not within each prompt's candidate list.

**Reproduction checks.** I rebuilt the candidate sets from the raw data with `gem_rank.py`'s sampling: gems plus `random.Random(f"0/{key}").sample(sorted(others), min(cap, n))`, cap 512 for the gem-style runs and cap 128 for k60–k63. For all 8 runs:
- gem and distractor totals match the summaries exactly (for example 101 gems and 34,087 distractors).
- every saved per-prompt percentile lies on the half-step grid that the rebuilt sample size implies.

k60–k63 were produced by a script version that was never committed (`script_sha256` 6812c5…/f31ec5…). I assumed the same sampling, and the counts and grids match. On these exact sets the char-length baseline is 34.4% on dev, not the logbook's 34.8%; that figure was probably computed on full sheets.

## Numbers

Percentiles are median gem percentiles: lower is better, and random is 50%. Δ = model − baseline in percentage points. All CIs are 95% paired bootstraps over prompts (5,000 resamples, rng seed 0, the same scheme as `gem_rank.summarize`).

### Dev, 84 prompts, cap 512, gem prompt

| run | model | char length (34.4) | token length (41.8) | surface, learned (29.5) | word rarity (29.6) | in-sample oracle length (25.9) |
|---|---|---|---|---|---|---|
| q7b_base | 34.6 [19.3, 50.2] | +0.2 [−18.8, 17.8] | −7.3 [−23.3, 9.8] | +5.0 [−12.0, 21.8] | +5.0 [−12.8, 22.5] | +8.6 [−7.3, 28.2] |
| q14b_base | 32.7 [22.2, 45.4] | −1.7 [−16.1, 11.0] | −9.1 [−23.5, 3.3] | +3.2 [−10.2, 16.9] | +3.1 [−9.8, 16.5] | +6.8 [−6.0, 21.4] |
| q30b_base | 26.3 [21.4, 38.7] | −8.1 [−21.8, 8.2] | −15.6 [−28.6, 0.5] | −3.3 [−13.6, 11.1] | −3.3 [−11.6, 12.1] | +0.4 [−9.4, 19.5] |
| **dpo_q30b_gem_v1** | **14.2 [6.2, 22.4]** | **−20.2 [−36.1, −8.6]** | **−27.7 [−41.9, −16.7]** | **−15.4 [−28.8, −5.0]** | **−15.5 [−26.9, −4.7]** | −11.8 [−22.7, 2.3] |

DPO against the other metrics, still paired:

| baseline | Δ mean percentile | Δ recall@10 | Δ MRR |
|---|---|---|---|
| char length | −17.0 [−24.0, −9.9] | +13.1 [3.6, 22.6] | +6.8 [2.6, 12.0] |
| in-sample oracle length (fit on dev itself, an upper bound for any length-only ranker) | −9.2 [−16.4, −1.9] | +11.9 [3.6, 20.2] | +6.4 [2.4, 11.3] |

- DPO's length-normalised percentile (15.5%) is also below char length: −18.9 [−35.1, −4.9].
- The base models beat the *token*-length ranker only on the mean (for example q30b −12.3 [−19.5, −5.2]). That ranker is weaker than char length because token counts tie heavily.

### Cap-128 list-format runs (7B)

| run | model | vs char length | vs token length | vs surface, learned |
|---|---|---|---|---|
| k60_base84 (dev) | 39.5 | +4.5 [−11.1, 15.6] | −2.9 [−14.8, 7.2] | +5.9 [−4.7, 18.2] |
| k60_clean84 (dev) | 37.1 | +2.1 [−12.9, 15.6] | −5.3 [−16.0, 7.7] | +3.5 [−6.6, 18.3] |
| k62_rank84 (dev, RFT champion) | 32.4 | −2.5 [−19.1, 9.8] | −10.0 [−22.1, 2.0] | −1.2 [−11.6, 12.8] |
| k63_rank61b (val, RFT champion) | 34.4 | −12.9 [−27.7, 3.1]; mean −7.9 [−14.9, −1.2] | −19.1 [−31.2, −1.9] | −3.1 [−21.5, 15.6] |

On val, gems are relatively longer: the char-length baseline is 47.3% there, so length is useless on val. On that split the champion's 34.4% beats length on the mean but not a learned surface ranker.

### Stratified by the gem's length percentile (dev, cap 512)

`len pct` is the char-length ranker's percentile for the prompt: low means the gem is shorter than most distractors. Cells give the median model percentile.

| stratum | n | len pct | q7b | q14b | q30b | DPO | DPO − q30b (share of prompts improved) |
|---|---|---|---|---|---|---|---|
| gem short (<0.2) | 24 | 6.7 | 18.4 | 23.9 | 26.7 | 11.9 | −12.0 (83%) |
| mid (0.2–0.5) | 29 | 29.5 | 19.3 | 28.3 | 14.6 | 5.9 | −4.6 (79%) |
| gem long (≥0.5) | 31 | 71.2 | 50.7 | 50.2 | 38.3 | **23.0** | −14.1 (74%) |

- **Regressing DPO − base on len pct:** slope −0.10 [−0.29, 0.06]. The DPO gain does not depend on whether the gem is short. If the gain came from learning "short", the slope would be clearly positive and the gem-long stratum would get worse.
- **Regressing each model's per-prompt percentile on len pct:** R² is 0.07–0.12 for the base models and 0.05 for DPO, with Spearman 0.2–0.3. So the base models match the length baseline in the *median* while ordering gems differently prompt by prompt; they are not simply length rankers. The val champion (k63) leans on length more (R² 0.30).
- **Caveat:** comparing a model with the length ranker *within* a stratum is biased by regression to the mean. That is why the table reads off DPO − base, which both models share, and DPO's absolute 23% on long-gem prompts, rather than model − length per stratum.

## Method

Scripts are in `/Users/pranavbelligundu/.claude/jobs/7ab3cc1a/tmp/`:
- `gem_rank_length.py` → `gem_rank_length_results.json`, which includes a per-prompt table of keys, lengths and percentiles, with no answer text
- `gem_rank_zipf.py` → `gem_rank_zipf_results.json`
- `gem_rank_band_null.py`

Run them from the repo root with `HF_HUB_OFFLINE=1`. Only tokenizers are loaded, not models.

The baselines, each scored with `gem_rank.rank_metrics`' rule (best gem; ties count 0.5):
- **char length:** −len(answer).
- **token length:** −(token count of the scored string), using each run's own tokenizer, the run's format and +EOS for the gem style.
- **length learned:** log-odds of being a gem for each char length, from the 640 clean train prompts that have gems (cap-512 candidate sets).
- **surface learned:** L2 logistic regression on chars, log chars, words, tokens, digit, punctuation, Capitalized and ALLCAPS, fit on the same train sets (the DPO training prompts, so dev is excluded). In the train data gems have a median length of 10 vs 11 for other answers.
- **in-sample oracle length:** the same table fitted on dev's own candidates. It is an optimistic ceiling for any function of length.
- **word rarity:** −`wordfreq.zipf_frequency(answer, "en")`.

## Proposed length-controlled metric: `gem_rank_lm`

1. **Candidates:** unchanged (gems plus up to 512 distractors, seed `0/{key}`).
2. **Band:** for each gem g, B(g) = the distractors with |chars(d) − chars(g)| ≤ 2. If |B(g)| < 32, use the 32 distractors nearest in char length, with ties broken by string. On dev, |B| has median 107 and 10th percentile 33; 4 of 84 prompts need the fallback.
3. **Score:** p(g) = (#{d ∈ B(g): s(d) > s(g)} + 0.5·#{s(d) = s(g)}) / |B(g)|, with s = the total log-prob already computed. The prompt value is min over gems.
4. **Report:** the median and mean over prompts, with a paired bootstrap against the base model.

Null references on dev under this metric:

| ranker | median |
|---|---|
| char length | 49.5% [45.6, 53.0], so the band removes length as intended |
| random | 50% |
| word rarity | 30.5% [26.9, 37.7], so a prompt-free rarity prior still scores well |

5. **Prompt-shuffle control.** Re-score each prompt's candidates under a different dev prompt (a fixed derangement, seed 0). Report `prompt_gain` = gem_rank_lm(matched) − gem_rank_lm(shuffled), paired. Claim knowledge only if `prompt_gain`'s CI excludes 0. Otherwise the model has a string prior, which can still be useful, but it is not prompt knowledge.
6. **Secondary checks:** the same percentile within an exact token-count match (the length effect of a total log-prob is per token), and a per-prompt residual rank (score − OLS fit on token count, fitted on that prompt's candidates).

## GPU re-score needed (not run)

**Patch.** Make a new copy of `gem_rank.py` (do not edit the existing one) with `--save-scores` and `--shuffle-prompts`. Save `results/NAME.scores.jsonl`, which the `results/*.jsonl` pattern already gitignores, with one line per prompt holding key, n_gems and arrays in `gems + sample` order: is_gem, char_len, n_tokens, raw logprob, norm logprob. Leave the answer text out; the order is reproducible from the seed.

**Runs**, all on dev with the same settings as the saved runs (style `gem`, cap 512, seed 0, thinking off). Times come from the saved runs:

| run | time |
|---|---|
| `dpo_q30b_gem_v1` (adapter `adapters/dpo_q30b_gem_v1`) | about 430 s |
| `q30b_base` | about 860 s |
| those two again with `--shuffle-prompts` | the same |
| optional: q7b base | about 880 s |
| optional: q14b base | about 1,900 s |

The 30B pair with the shuffle control takes about 45–60 min. Everything takes about 1.5–2 h.

**Analyses enabled:**
- `gem_rank_lm` and its token-matched variant
- conditional logistic regression with prompt fixed effects: is_gem ~ model score + log chars + tokens + Zipf
- `prompt_gain`

If DPO's advantage over base survives the band and keeps a positive `prompt_gain`, it is evidence of prompt knowledge rather than a string prior. Only after that should it go to val.
