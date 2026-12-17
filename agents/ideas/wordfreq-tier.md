# Does word frequency predict tier? (Dec 17, CPU only, train sheets only)

Wave 1 check from `agents/next_steps.md`. Subagent report, reviewed by Claude Code. Scripts were scratch files, not committed.


## Verdict

**Zipf is a weak, real signal. It is not the game's familiarity database, and it cannot assign tiers.** As a binary
"Deep Cut-or-not" label for real off-sheet answers it adds little, because almost everything is Deep Cut anyway.

- Separation is moderate. Phrase Zipf AUC for Deep Cut + gem vs lower tiers is **0.72 pooled [0.70, 0.74]** and
  **0.70 mean per prompt [0.69, 0.71]**. It is about the same in every month and every sheet-size bucket. If tiers were
  set mechanically from a frequency list like wordfreq, this would be well above 0.9.
- A small logistic model (Zipf variants plus token count) reaches **0.79 pooled [0.76, 0.82]** and **0.75 per prompt
  [0.74, 0.76]** under 5-fold CV grouped by prompt. Length, casing and within-sheet rank add nearly nothing on top of
  the Zipf variants.
- Common words are still mostly Deep Cut. On sheets with at least 1,000 answers, answers with Zipf > 4.5 are 82% Deep
  Cut. Examples: "Personal" (book), "Last Will" (board game), "Get Lost" (Disney song). A "low tier" flag is right
  only 10-25% of the time at any threshold. **Zipf cannot identify Plankton, Schooler or Rare.**
- **The prior already does most of the work.** On sheets with at least 1,000 answers, 92.6% of accepted answers are
  Deep Cut or gem. Comparing mean tier counts on small and large sheets, about 93-94% of the answers missing from
  small sheets should be Deep Cut. Small sheets lack Rares and Deep Cuts, not Planktons. The expected points of an
  answer change by only about 6 across the whole Zipf range: 84.6 at Zipf 0 vs 78.5 at Zipf > 4.5 on large sheets.
- **For training, the bottleneck is validity, not tier.** A verified-real off-sheet answer is worth about 80-85 points
  in expectation, whatever its Zipf. Zipf 0 also marks every invented string, so Zipf must never stand in for an
  existence check.

### Proposed rule

Apply it only to off-sheet answers that have already been checked as real, for example by an exact Wikipedia title or
the WikiToolBox. Never use it to decide validity.

1. **Hard label (high precision):** label the answer Deep Cut (85) if `phrase_zipf == 0` or the logistic model gives
   `p >= 0.95`. On held-out prompts from large train sheets (grouped CV):
   - `phrase_zipf <= 0`: precision **0.986 [0.978, 0.991]**, recall **0.35 [0.31, 0.39]**
   - logistic `p >= 0.95`: precision **0.980 [0.971, 0.987]**, recall **0.50 [0.46, 0.54]**
   - logistic `p >= 0.90`: precision **0.973 [0.960, 0.981]**, recall **0.65 [0.59, 0.69]**
   - simple fallback with no model, `phrase_zipf <= 2.0`: precision **0.972 [0.960, 0.980]**, recall **0.52 [0.47, 0.56]**

   The base rate on these sheets is 0.926, so these rules cut the non-Deep-Cut rate from about 7.4% to 1.4-2.8%.
2. **Otherwise use a soft label, not "unknown":** give real answers that fail the rule the calibrated expected score
   for their Zipf band (table below), about 79-84 points. Any rule that hard-labels them as low tier is wrong 75-90%
   of the time.
3. **Don't estimate Rare vs Plankton/Schooler from Zipf.** Deep Cut vs Rare AUC is only 0.69 [0.66, 0.72] on large
   sheets, and Rare vs Plankton+Schooler is 0.64 [0.60, 0.68].

Simplest usable version: a verified-real off-sheet answer gets 85 if `phrase_zipf <= 2.0`, otherwise about 81. That
is barely different from labeling every verified-real answer as a Deep Cut.

### Caveats

- **The off-sheet population is not the on-sheet population.** Real answers that a model names and that are missing
  from a small sheet may skew either more popular (models favor famous things) or more obscure (popular answers are
  already on small sheets). The precision figures come from on-sheet answers. Spot-check a sample against a later,
  larger sheet for the same category before trusting them.
- **Invented answers have Zipf 0.** A rule that rewards low Zipf without an existence check rewards invention.
- **`phrase_zipf` strips non-ASCII letters** ("Mbappé" becomes "mbapp", Zipf 0). That affects 3.3% of train answers,
  47% of which then score 0. Example: "Kylian Mbappé" is Plankton but scores Zipf 0. A fix such as `unidecode` or
  wordfreq's own tokenizer would help a little, but it would not change the verdict.
- **wordfreq has no multiword n-gram table.** For a phrase it returns a combined estimate from token frequencies.
  So the "full-phrase lookup" is identical to `phrase_zipf` (AUC 0.721 for both). Titles made of common words ("All
  The Way Live") look common to Zipf but are Deep Cuts. That is most of what the logistic model's extra
  `mintok`/`meantok` terms correct (coefficients: phrase -4.9, mintok +3.1, meantok +1.8, standardized).
- Low-tier counts per sheet barely grow with sheet size (Plankton about 5-7, Schooler about 14-46), while Rare and Deep
  Cut grow a lot. This fits an editor or LLM who singles out the common answers per prompt, with Deep Cut as the
  default for everything else. That reading is an inference, not something we have checked.
- Everything here uses train sheets only (Jul 16-Oct 31, 755 prompts). Val and test were not touched. The thresholds
  were picked on train with grouped CV and are not validated anywhere else.

## Numbers

Positive class = `deepcut` + `krillion`; negative = `plankton`, `tooclever`, `schooler`, `rare`. Lower Zipf counts as
more likely positive. CIs are 95% bootstraps over prompts with 1,000 resamples. "Per-prompt" is the mean of
within-sheet AUCs, over the 754 prompts that have both classes.

Train: 755 prompts, 548,582 answers, 87.9% Deep Cut + gem.

### Per-tier medians (phrase Zipf; all train)

| Tier | n | median Zipf | share Zipf = 0 | median tokens | median chars |
|---|---|---|---|---|---|
| plankton | 3,813 | 3.92 | 0.00 | 1 | 7 |
| tooclever | 521 | 2.88 | 0.04 | 1 | 9 |
| schooler | 14,246 | 3.61 | 0.01 | 1 | 9 |
| rare | 47,777 | 3.18 | 0.05 | 2 | 10 |
| deepcut | 481,282 | 2.03 | 0.33 | 2 | 13 |
| krillion (gem) | 943 | 2.41 | 0.24 | 2 | 10 |

On sheets with at least 1,000 answers the medians are plankton 3.96, schooler 3.70, rare 3.08, deepcut 1.90 and gem
2.28. The order is monotone except Too Clever. Gems are more common words than ordinary Deep Cuts.

### Single-feature AUC, Deep Cut + gem vs lower tiers

| Feature | Pooled | Per-prompt mean |
|---|---|---|
| phrase_zipf (krillion.tools) | 0.721 [0.697, 0.742] | 0.702 [0.693, 0.713] |
| full-phrase wordfreq | 0.721 [0.696, 0.744] | 0.702 [0.693, 0.712] |
| min-token Zipf | 0.714 [0.690, 0.737] | 0.697 [0.687, 0.706] |
| mean-token Zipf | 0.634 [0.611, 0.659] | 0.642 [0.633, 0.652] |
| max-token Zipf | 0.527 [0.492, 0.567] | 0.589 [0.577, 0.600] |
| within-sheet Zipf percentile | 0.656 [0.631, 0.686] | 0.702 [0.693, 0.712] |
| token count (more = DC) | 0.628 [0.586, 0.664] | 0.573 [0.565, 0.581] |
| char length (longer = DC) | 0.646 [0.595, 0.695] | 0.599 [0.590, 0.608] |
| all tokens known to wordfreq (no = DC) | 0.641 [0.625, 0.660] | 0.575 [0.569, 0.581] |
| has a capitalized word | 0.523 [0.496, 0.564] | 0.500 [0.499, 0.500] |

### Phrase Zipf AUC by month and by sheet size

| Slice | Prompts | Pooled | Per-prompt mean |
|---|---|---|---|
| 2026-07 | 111 | 0.651 [0.606, 0.689] | 0.688 [0.662, 0.714] |
| 2026-08 | 217 | 0.649 [0.602, 0.697] | 0.692 [0.674, 0.711] |
| 2026-09 | 210 | 0.721 [0.686, 0.755] | 0.715 [0.695, 0.733] |
| 2026-10 | 217 | 0.721 [0.690, 0.751] | 0.708 [0.692, 0.723] |
| < 500 answers | 567 | 0.658 [0.637, 0.678] | 0.704 [0.691, 0.715] |
| 500-1,000 | 84 | 0.694 [0.671, 0.722] | 0.699 [0.676, 0.721] |
| ≥ 1,000 | 104 | 0.712 [0.679, 0.743] | 0.699 [0.678, 0.722] |

Within sheets the AUC is flat at about 0.70 everywhere. The pooled number is lower on small and early sheets because
their mix of prompts differs.

### Pairwise tiers (phrase Zipf)

| Comparison | Pooled | Per-prompt mean |
|---|---|---|
| Deep Cut vs Rare, all | 0.693 [0.669, 0.714] | 0.655 [0.645, 0.665] |
| Deep Cut vs Rare, ≥ 1,000 | 0.691 [0.664, 0.718] | 0.681 [0.660, 0.702] |
| Deep Cut vs Rare, < 500 | 0.620 [0.600, 0.640] | 0.648 [0.636, 0.661] |
| Deep Cut vs Plankton+Schooler+Too Clever, all | 0.792 [0.762, 0.822] | 0.763 [0.752, 0.774] |
| Deep Cut vs Plankton+Schooler+Too Clever, ≥ 1,000 | 0.806 [0.745, 0.858] | 0.775 [0.750, 0.799] |
| Rare vs Plankton+Schooler | 0.639 [0.604, 0.681] | 0.680 [0.669, 0.691] |

### Logistic model, 5-fold CV grouped by prompt (out-of-fold)

| Features | Pooled (all) | Per-prompt (all) | Pooled (≥ 1,000) | Per-prompt (≥ 1,000) |
|---|---|---|---|---|
| phrase only | 0.712 [0.690, 0.734] | 0.702 [0.692, 0.712] | 0.698 [0.669, 0.728] | 0.699 [0.679, 0.721] |
| Zipf family (phrase, min, mean, max, fraction known) | 0.790 [0.759, 0.818] | 0.743 [0.734, 0.753] | 0.771 [0.717, 0.824] | 0.755 [0.731, 0.778] |
| + token count, char length | 0.794 [0.762, 0.824] | 0.748 [0.739, 0.757] | 0.775 [0.719, 0.825] | 0.762 [0.737, 0.786] |
| + casing, digit | 0.794 [0.762, 0.824] | 0.747 [0.738, 0.757] | 0.774 [0.719, 0.824] | 0.762 [0.738, 0.787] |
| + within-sheet percentile and offset from sheet median | 0.801 [0.768, 0.830] | 0.746 [0.737, 0.755] | 0.774 [0.716, 0.822] | 0.759 [0.734, 0.782] |

### Calibration by Zipf band (sheets with ≥ 1,000 answers)

| Phrase Zipf | n | P(Deep Cut or gem) | Mean points |
|---|---|---|---|
| 0 | 135,847 | 0.986 | 84.6 |
| (0, 1.5] | 33,714 | 0.954 | 83.8 |
| (1.5, 2.0] | 36,707 | 0.937 | 83.3 |
| (2.0, 2.5] | 38,428 | 0.915 | 82.6 |
| (2.5, 3.0] | 44,089 | 0.902 | 82.1 |
| (3.0, 3.5] | 43,933 | 0.888 | 81.6 |
| (3.5, 4.0] | 39,843 | 0.875 | 80.9 |
| (4.0, 4.5] | 26,448 | 0.846 | 79.8 |
| > 4.5 | 18,041 | 0.818 | 78.5 |

Among answers labeled Deep Cut by `Zipf <= 2.0` on large sheets: 97.2% Deep Cut, 2.6% Rare, 0.2% Schooler, 0.01%
Plankton.

### Off-sheet prior (mean answers per sheet, by sheet size)

| Bucket | plankton | tooclever | schooler | rare | deepcut | gem |
|---|---|---|---|---|---|---|
| < 500 | 4.5 | 0.9 | 13.5 | 27.9 | 77.4 | 1.2 |
| 500-1,000 | 5.9 | 0.1 | 21.4 | 81.1 | 608.9 | 1.5 |
| ≥ 1,000 | 7.1 | 0.0 | 46.2 | 241.5 | 3,713.8 | 1.4 |

The difference between the ≥ 1,000 and < 500 rows is about 2.6 Plankton, 33 Schooler, 214 Rare and 3,636 Deep Cut,
so about 93.5% Deep Cut. This is rough: large sheets come from more open prompts.

## Method

- Data: `krillion.data.load_sheets()` restricted to `load_splits()["train"]` (755 prompts). No val or test sheet was
  loaded into any analysis. Sheet text was kept in memory only; nothing per-answer was written to disk.
- Features per answer: `phrase_zipf` (krillion.tools); full-phrase `wordfreq.zipf_frequency` on the same cleaned text;
  token Zipf over `wordfreq.tokenize` tokens of 2 or more characters (min, mean, max, fraction known); token count;
  character count; all-known flag; capitalization; digit; within-sheet percentile of phrase Zipf; phrase Zipf minus
  the sheet median.
- AUC: Mann-Whitney from per-prompt histograms of exact Zipf values (quantile bins for model scores). The pooled
  bootstrap resamples prompts with multinomial weights. The per-prompt mean bootstrap resamples per-prompt AUCs.
- Logistic: numpy IRLS with a small L2 penalty. Features are standardized on the training folds, with squared and
  "== 0" terms for the Zipf columns. 5 folds are assigned by prompt. Precision and recall come from out-of-fold
  scores; their CIs are prompt bootstraps.
- CPU only, about 30 s per run. Scripts: `/Users/pranavbelligundu/.claude/jobs/7ab3cc1a/tmp/zipf_tier.py` (main;
  output in `zipf_tier.out`), `zipf_followup.py` (coefficients, off-sheet prior, examples) and `zipf_followup2.py`
  (non-ASCII share, points by band).
