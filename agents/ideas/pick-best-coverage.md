# How many of the model's own answers would a chooser need?

Proposed 2026-12-25 · [Agent logbook](../logbook.md) · Piece 1 of `agents/plans/pick-best-answer.md` (PR 5)

**Question** How fast does the share of prompts with a Deep Cut or better among the model's listed answers grow with
list size, and does an untrained think-then-pick prompt already choose well?

**Hypothesis** Lists of 8 or more hold a Deep Cut on many more prompts than the first answer hits, but validity per
answer falls as the list grows. The untrained think prompt chooses no better than a random pick from its own list.

**Expected effect** Best listed answer at least 10 points of `deepcut+` above the list-of-5 first answer at size 8 for `rft_dc_first`. It was
trained on lists of up to 5, so it may stop at 5 however many are asked for; the report shows how many it wrote.

**Method** `bash scripts/run_pick_best.sh` on the Mac. Three models (`rft_dc_first`, `distill_a_it100`, untouched 7B), six
settings each (lists of 3, 5, 8, 12 and 16, and think-then-pick with 6-8 candidates), 84 dev prompts, greedy,
`semi_strict`, one prompt at a time for real latency. It tries 4 prompts first and stops if any takes over 20 s.

- **Best** is a perfect chooser and **random** a uniform pick, both from every answer listed. Best grows by luck with list
  size, so read it next to random and validity per answer.
- **Independent samples** come from committed 32-sample dev runs (`k61_base84`, `rft_dc_first_it100_dev84`), computed
  exactly from each prompt's Deep Cut rate. They are at temp 0.7 and can repeat an answer.
- **Gate**, set by the plan before running: at some size within 20 s, best beats the same model's list-of-5 first answer by at
  least 10 points. The gap to the list's own first answer is secondary, because a longer list can weaken its own first
  answer and look better for it.

**Cost** About 1,500 greedy generations. Estimate: under an hour of GPU time.

**Available before the run** From the committed samples, the chance that n independent answers include a Deep Cut:

| model | n=3 | n=5 | n=8 | n=12 | n=16 |
|---|---|---|---|---|---|
| untouched 7B | 11.9 | 15.5 | 19.1 | 22.2 | 24.4 [16.4, 33.0] |
| `rft_dc_first` | 20.0 | 26.9 | 34.3 | 41.3 | 46.5 [37.5, 55.6] |

**Results** Not run yet: the models are only on the Mac.
