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

**Results, 2026-12-25** (`results/pick_best/REPORT.md`, commit `eae090a`; rescored from the saved outputs with the same numbers)

`deepcut+`, % of 84 dev prompts:

| | list-of-5 first answer | best of 5 | best of 8 | best of 16 | random from 16 | think, first answer |
|---|---|---|---|---|---|---|
| `rft_dc_first` | 13.1 | 26.2 | 31.0 | 33.3 | 8.4 | 9.5 |
| untouched 7B | 8.3 | 21.4 | 21.4 | 31.0 | 5.0 | 6.0 |
| `distill_a` | 11.9 | 21.4 | 22.6 | 22.6 | 7.1 | 1.2 |

- **The gate passes.** `rft_dc_first` at 8: +17.9 [9.5, 26.2] over its list-of-5 first answer, slowest prompt 1.8 s. It also
  passes at 5, 12 and 16. This is a perfect chooser's ceiling, not a forecast.
- **Most of the gain is there by 8.** 5 to 8 adds +4.8 [1.2, 9.5]; 8 to 16 adds +2.4 [-2.4, 7.1], within noise, while validity per
  answer falls from 62.5% to 57.4%. Asked for 16, it writes 11.3 distinct answers on average.
- **The model's order is weak.** Its first answer beats a random pick from its list of 16 by +4.7 [-0.5, 10.5], within noise.
- **Untrained thinking doesn't help.** It lists Deep Cuts on fewer prompts (16.7% for `rft_dc_first`) and submits no more of them
  than answering directly (-3.6 [-10.7, 3.6]). When one was listed it picked it 8 times out of 14, which beats random
  (+5.2 [1.0, 10.2] over all prompts) but rests on very few prompts.
- **The written rule check is close to uninformative** for `rft_dc_first`: 75.7% of `fits: yes` candidates are on the sheet,
  against 74.1% of all candidates.
- **For the untouched 7B, thinking is safer:** `valid@1` +23.8 [10.7, 36.9], with no gain in Deep Cuts.
- **`distill_a` adds no coverage in one list** (it repeats itself and writes 6.6 answers when asked for 16), and it loops on the
  think prompt: 64 of 84 outputs hit the token cap. Its wider coverage appears only across separate samples.
- One list of 8 holds about as many Deep Cuts as 8 separate samples (31.0% against 34.3%); at 16 the list falls behind
  (33.3% against 46.5%). Different temperatures, not a paired test.

**Limits** No 40-miss audit was done, so off-sheet answers aren't split into invented, wrong and alias. Three models and six
settings were tried on 84 prompts, so don't read small differences between them.

**Follow-up, set before running** Does asking for a different subcategory per answer (wording from `krill-explore`) widen the
list? `rft_dc_first`, sizes 8 and 16, same decoding, paired against the plain list of the same size. **Expected:** more distinct
answers and a few points more coverage, with lower validity. **Adopt** it for generating candidates only if best `deepcut+`
is higher with a paired interval excluding 0. About 10 minutes on the Mac:

```bash
bash scripts/run_pick_best_subcat.sh
```

**Follow-up result, 2026-12-25: not adopted.** The model ignored the instruction, so this doesn't test whether subcategories
help: 8 of 664 lines at size 8 and 16 of 1,340 at size 16 had a label, all on one prompt. Best `deepcut+` against the plain
list of the same size: -1.2 [-6.0, 3.6] at 8 and -2.4 [-9.5, 4.8] at 16; `valid@1` +6.0 [-2.4, 14.3] at both. All within
noise. The untouched 7B might follow the format, but it starts from lower coverage at size 8.
