# Evaluation and M0 instruments

Not a training type. Every track above depends on it. This covers the splits, the harnesses, and the
measurement work from Dec 12-13 (`GOAL.md` milestone M0), most of it done by the hourly Codex runner.

## Plan (`GOAL.md` M0)

- Implement `gem@1`, `gem_rank` and `gem_recall@32` on the first submitted answer, with semi-strict matching and
  prompt-level bootstrap CIs. Use a paired bootstrap for comparisons.
- Create the dev split and `results/LEDGER.jsonl`.
- Measure the current champion (`q7b4_rft_list_it100` on the 7B-4bit) on dev and val, then once on test. That
  test result is the baseline every later model must beat.
- Idea record: [ideas/gem-rank.md](../ideas/gem-rank.md). Run record:
  [ideas/20261212-195931-e8b05968.md](../ideas/20261212-195931-e8b05968.md).

## Splits

| Split | Prompts | Gems | Dates | Use |
|---|---|---|---|---|
| train | 755 | 943 | Jul 16-Oct 31 | Training. Sheets are partial early on (median 58 answers in July, 589 in October) |
| dev-train | 657 | | Jul 16-Oct 17 | Training while iterating on dev |
| dev | 84 | 101 | Oct 18-31, minus 14 near-duplicates | Day-to-day iteration. Median sheet 925 answers |
| val | 61 | 62 | Nov 1-10 | Promotion only. Every run goes in the ledger |
| test | 128 | 137 | Nov 11-30 | Locked: baseline and milestone checks, at most once per 7 days |

Rows from Dec 1 on have popularity-derived tiers and are never used as gem labels
([krillion-game.md](../krillion-game.md#the-dataset-we-use)). A dev prompt shares no prompt
text with a dev-train prompt (checked Dec 13).

## Harnesses

| Script | What it measures |
|---|---|
| `scripts/evaluate.py` | Samples plus greedy, legacy game score, list metrics, bootstrap CIs. Val and test only |
| `scripts/compare.py` | Runs side by side. Unpaired |
| `scripts/audit_sample.py` | 30 misses for hand labels (invented, wrong, format, alias) |
| `scripts/dev_control.py` | `GOAL.md` first-answer metrics on dev or val, 32 samples, paired `--against`, saves 40 seeded misses, writes the ledger |
| `scripts/gem_rank.py` | Log-probability rank of each gem among up to 512 same-sheet answers (`GOAL.md` asks for up to 2,000) |
| `scripts/daily.py` | `found@1` and `uncommon@1` on each new December day, paired against the untouched 7B. Tracking only ([daily-tracking](../ideas/daily-tracking.md)) |
| `scripts/prepare_dev.py` | Rebuilds `data/dev.json` and checks the counts |
| `scripts/audit_training.py` | Checks a training file for prompts from dev, val or test |
| `scripts/model_release.py`, `scripts/play.py` | Packaging and on-demand play |

Lost in the Dec 13 consolidation, because they existed only in the Codex experiment worktree:
`scripts/dev_invention.py` (invention estimate with a prompt bootstrap), `scripts/historical_overlap.py`
(contamination join), the `m0_*` restart and transaction scripts, and the hand-label files
`k62_hist84.invention.jsonl` and `k63_hist61.invention.jsonl`. The method for each is written up in the run
record.

## Experiments

### Before M0

- Entry 002 (Dec 1): 3 Krillion matches in 4 runs x 2,048 samples, one of them a matcher false positive ("Bubu
  Chicken" matched "Hulu chicken"). Led to the `semi_strict` matcher.
- Entry 013 (Dec 12): 2 gem guesses in 65,399 across all saved runs. A shallow-feature gem probe (logistic
  regression on Zipf frequency, length, capitalization and MiniLM embeddings) put the gem at a median percentile
  of 27-42% of its sheet, and at rank 1 for 0 of 61 val prompts. Gems need knowledge and taste.

### M0 runs (Dec 12-13)

All on the 7B-4bit, list prompt, temp 0.7 and 32 samples unless noted. Model results are also in the training
docs.

| Run | Adapter | Split | What | Result |
|---|---|---|---|---|
| `m0_base_dev84`, `m0_pilot_dev84` | none, `m0_clean_pilot_01` | dev | Greedy first answer | valid 46.4% vs 48.8%, Deep Cut+ 8.3% vs 3.6%, no gems |
| `k59_clean84`, `k61_base84` | `m0_clean_pilot_01`, none | dev | 32 samples | valid 36.9% vs 38.3%, 0 gems in 5,376 draws |
| `k60_base84`, `k60_clean84` | none, `m0_clean_pilot_01` | dev | Gem rank | median percentile 39.5% vs 37.1%, paired CI crosses 0 |
| `k62_hist84`, `k62_rank84` | `q7b4_rft_list_it100` | dev | Contaminated baseline | gem@1 0.86%, all from one trained prompt; invented 4.0% [0.9, 8.0] |
| `k63_hist61`, `k63_rank61b` | `q7b4_rft_list_it100` | val | M0 val baseline | valid 57.1%, Deep Cut+ 9.3%, gem@1 0, invented 6.4% [2.1, 11.4], gem rank 34.4% |
| `k64_time84` | `q7b4_rft_list_it100` | dev | Latency, one answer | mean 1.04 s [0.98, 1.10], max 1.90 s; limit is 20 s |
| `k65`-`k69` | `q7b4_rft_list_it100` | dev, synthetic | Restart, crash recovery, ledger safety | Reproduced every draw and interval exactly after interruption. Infrastructure only |
| `q7b_base_gem_rank84`, `q7b_base_gem_dev84` | none, gem prompt | dev | Gem-prompt baseline | gem rank 34.6%; gem@1 0.11%, 3 gems in 2,688 draws |

A private release preview (`releases/preview`, 88 MiB) reloaded offline and answered four synthetic prompts.
It isn't eligible for M3.

### Invention audits (40 misses each, agent labels)

| Run | Split | Invented | Wrong | Format | Alias |
|---|---|---|---|---|---|
| `k62_hist84` | dev | 4 | 13 | 2 | 21 |
| `k63_hist61` | val | 6 | 21 | 1 | 12 |

On dev, more than half the misses were real answers missing from the smaller sheets. Miss rate overstates
invention there, so invention has to come from labels.

## Status and lessons

- M0 is incomplete: the test baseline hasn't run. Test is locked until after Dec 19, 17:40 PT, because of the
  Dec 12 replay ([knowledge-base-player.md](knowledge-base-player.md)). There is no `results/CHAMPION.json` yet.
- Any adapter trained on the full train split is contaminated on dev. Train on the 657 dev-train prompts when
  comparing on dev.
- At 84 prompts a single run's validity CI is about ±8 points; paired CIs on the same prompts were about ±5.
  Use paired comparisons.
- Gem@1 bootstrap intervals can't resolve events that never happened. With 0 gems, report draws and prompts.
