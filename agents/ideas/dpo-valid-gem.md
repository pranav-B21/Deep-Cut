# Wave 2 F: DPO from the control, validity plus gem taste (`dpo_valid_gem`)

**Why** The 30B DPO on sheet gem pairs learned a prompt-specific gem preference that transfers to unseen dev gems
with length controlled (`gem_rank_lm` 24.6% vs base 37.8%; prompt gain −12.0 [−20.0, −4.2];
[gem-rank-length.md](gem-rank-length.md)), but its validity collapsed (42% → 16%). Likely causes: the SFT anchor
trained directly on sheet gems the model didn't know, and pairs pushed down real Deep Cuts. This run keeps the taste
signal and guards validity with on-policy pairs.

**Hypothesis** DPO from the clean control with (V) own valid ≻ own invented, (R) own Deep Cut ≻ own common answer,
and (G) sheet gem ≻ own Deep Cut, with the anchor only on the model's own valid answers, improves gem ranking like
the 30B DPO while keeping validity and Deep Cut+@1 at the control's level.

**Expected effect** Against the control on dev: `gem_rank_lm` (list format) better with a paired CI excluding 0 and
a positive prompt gain; valid@1 and Deep Cut+@1 within 2 points (or better, from V and R); invented@1 ≤ ~6%;
gem@1 still ~0-0.5%.

**Method**
- Pairs from the same pool as E. Chosen and rejected are full list completions that differ only in the first answer.
  - V: rejected first answer is off-sheet on a sheet with ≥ 1,000 answers and has no exact Wikipedia title; chosen
    is one of the model's own valid answers on that prompt (Deep Cut+ preferred).
  - R: chosen own Deep Cut+, rejected own Plankton/Too Clever/Schooler on the same prompt.
  - G: chosen the sheet's gem (dev-train only), rejected one of the model's own valid Deep Cuts. Capped at about a
    third of pairs. No SFT anchor on G pairs.
- Training: `scripts/dpo_train.py` from `adapters/rft_clean657_it100` (reference = the control), LoRA settings
  matching the control, beta 0.1, anchor 0.15 on V and R pairs only (small trainer change: per-pair `anchor` flag),
  ~100-150 steps, checkpoints saved.
- Eval: `dev_control.py` as for E, paired against the control; `gem_rank_lm` matched and shuffled for F and the
  control; 40-miss audit.

**Decision rule** Keep F as a gem-taste candidate if `gem_rank_lm` improves with a CI excluding 0 and valid@1 and
Deep Cut+@1 are no more than 2 points below the control. If ranking improves but validity drops, report the trade-off
and don't adopt.

**Cost** Pair building ~CPU minutes plus batched Wikipedia title checks; training ~30-60 min; evals ~30 min.

## Implementation (Dec 17, CPU only)

- `scripts/prepare_dpo_valid_gem.py` builds the pairs from the pool into `data/sft/dpo_valid_gem.jsonl` (refuses to
  overwrite). Rows carry `pair_type` V/R/G and `anchor` (true for V and R). Both sides share the tail: the valid
  answers of one of the model's own completions on that prompt, minus the two first answers (max 4).
  V candidates are the 10 most frequent off-sheet answers per eligible prompt, minus fuzzy near-misses and list
  debris (text starting with punctuation); a candidate with a Wikipedia page under any of three spellings (as given,
  sentence case, title case; redirects followed) is removed, and a disambiguation or invalid title skips it.
  User-Agent `KrillionResearch/0.1`, 1 request/s, 50 titles/request, JSON cache in `data/cache/wiki_titles.json`.
- `scripts/dpo_train.py`: per-row `anchor` (default true) masks the NLL anchor; the masked sum is divided by the
  batch size, so all-anchored data gives the old loss. With `--init-adapter`, LoRA layout comes from the adapter's
  `adapter_config.json` (conflicting `--lora-*` flags are an error), the reference log-probs come from the model
  with the init adapter loaded (it always did), and only `lora_a`/`lora_b` are unfrozen. Dropout is inactive (the
  model stays in eval mode, as before). Saved adapters, including `step_N/`, keep the init adapter's config, so
  `mlx_lm.load(adapter_path=...)` works on them.
- Dry run on the first 112 pool prompts (all July, all sheets < 1,000 answers): V 0, R 201 (85 prompts), G 99 of 194
  after the 0.33 cap; 91 prompts covered. Only 62 of the 657 dev-train prompts have sheets of 1,000+, so V will be
  at most 186 pairs. With `--v-min-sheet 50 --limit 40` (to exercise the check): 177 candidates checked, 89 removed
  because a Wikipedia page exists, 11 skipped as disambiguation/invalid, 77 kept; 51 V pairs over 20 prompts.

**Changes before running (Dec 17)** (1) G pairs from Jul-Aug prompts are dropped after building: on small early
sheets "Deep Cut" covers 40-60% of answers, so pushing those down is noise. (2) `--sft-weight 0.22` instead of 0.15:
the anchor is now summed over anchored rows and divided by the batch size, so with ~1/3 unanchored G pairs 0.15 would
act like ~0.10. V is small (only 62 dev-train prompts have sheets ≥ 1,000 answers), as `GOAL.md` requires for
"not on the sheet" penalties.

**Evidence** (Dec 17, 15:16-17:13) Pairs: 1,309 after dropping Jul-Aug G pairs (R 914, G 250, V 145). DPO from the
control, 120 steps (32 min); final preference accuracy ~1.0, margin ~1.5.

| Dev, 84 prompts, list, temp 0.7, 32 samples | valid@1 | Deep Cut+@1 | gem@1 |
|---|---|---|---|
| control `rft_clean657_it100_dev84` | 46.4% | 10.2% | 0.04% |
| `dpo_valid_gem_v1_s80_dev84` | 18.3% | 10.9% | 0 |
| `dpo_valid_gem_v1_dev84` (step 120) | 16.6% [11.6, 22.3] | 9.9% [6.2, 14.5] | 0 |
| paired vs control (step 120) | **−29.8 [−37.0, −22.7]** | −0.2 [−3.9, 3.4] | |

Gem rank, list format, `gem_rank_lm` mean (50% = chance): control 42.8% matched / 43.2% shuffled; F 37.1% / 39.5%.
F vs control −5.8 [−8.0, −3.6]; difference in prompt gains −2.1 [−5.4, 1.3] (not prompt-specific).

40-miss audit (subagent): I 17 / W 15 / F 0 / A 8; **invented 35.4% of guesses [23.8, 48.2]** (control 5.4%),
invented-or-wrong 66.7%. Examples: "The Adventures of Briscoe Watson", "Bovenkarstplateau National Park",
"Camel toe powder". Output format was intact.

**Decision** Rejected. Same collapse as the 30B DPO: validity −30 points and invention ×6.5, with Deep Cut+@1 unchanged.
The small gem-rank gain is a prompt-blind prior, not the prompt-specific taste the 30B run showed. Likely cause: 70%
of pairs were R (own Deep Cut ≻ own common answer). Pushing toward "rarer" with preference pairs generalizes to
"stranger", the same failure as SFT on rare sheet answers, and the 145 V pairs and the anchor could not hold it.
**Lesson** Rarity pressure, whether by SFT on rare answers or by preference pairs, teaches invention unless validity
is enforced on the model's *own samples* (as RFT does). Don't run preference rounds that favor rarer answers
without an on-policy validity filter on what the model then generates (e.g. iterate: sample, keep valid, repeat).
