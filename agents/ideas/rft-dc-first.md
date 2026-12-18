# Wave 2 E: Deep-Cut-first RFT, round 2 (`rft_dc_first`)

**Why** `GOAL.md` (Dec 17) makes Deep Cut+ on the first answer the target. The clean control
(`rft_clean657_it100`, [rft-clean657.md](rft-clean657.md)) raised it from 5.8% to 10.2% on dev with lists built from
*base-model* samples. This is expert iteration round 2: sample the improved model, keep its own valid answers, and
train so the first answer is a Deep Cut or better.

**Hypothesis** Training on the control's own samples, with every list led by one of its own Deep Cut+ answers,
raises Deep Cut+@1 over the control without losing validity, because the model already produces those answers
(no new knowledge needed, unlike `sft_high`).

**Expected effect** On dev against `rft_clean657_it100_dev84` (paired): Deep Cut+@1 10.2% → 13-16%; valid@1 within
2 points; invented@1 (40-miss audit) ≤ ~6%. gem@1 ~0.

**Method**
- Pool: `scripts/sample_pool.py`, control adapter, 657 dev-train prompts × 16 lists, temp 1.0, list prompt
  (`data/sft/pools/rft_clean657_it100_train657.jsonl`).
- Data: per prompt, lists whose first answer is a Deep Cut+ the model sampled (strict match), the rest its other
  distinct valid answers by score; up to 2 lists per prompt with different first answers. Down-weight Jul-Aug
  prompts, where "Deep Cut" covers 40-60% of small sheets ([wordfreq-tier.md](wordfreq-tier.md),
  `agents/krillion-game.md`). On sheets under 1,000 answers, an off-sheet answer with an exact Wikipedia title may
  count as a Deep Cut (wordfreq showed a real answer is worth ~85 regardless of frequency). Seeded 24-prompt
  monitoring hold-out from dev-train.
- Training: fresh LoRA on the base 7B, the control's config (`configs/lora_7b4_rft_clean657.yaml`), 200 iters,
  checkpoints every 50.
- Eval: `dev_control.py` list, temp 0.7, 32 samples, `semi_strict`, paired against `rft_clean657_it100_dev84`;
  checkpoints 100 and 200. 40-miss invention audit on the better one.

**Decision rule** Adopt as the new control if Deep Cut+@1 beats the control with a paired CI excluding 0 and valid@1
is at most 2 points lower. Otherwise report within noise and keep the control.

**Cost** Pool ~45 min (shared with F), training ~16 min, two evals ~25 min.

**Caveat** The pool is sampled on prompts the control was trained on, so it partly replays the control's training
lists. That is normal for expert iteration; diversity comes from temp 1.0.

**Change before running (Dec 17)** Built **without** Wikipedia credit. The builder's dry run (50 July prompts) found
that an exact Wikipedia title confirms existence but not fit: about half of 218 accepted off-sheet answers didn't fit
the prompt ("Bishkek" for European capitals, "The Departed" for Ghibli films, "Paw Patrol" for cereal), and redirects
let misspellings through. The model's main error is real-but-wrong answers, so Wikipedia credit would train exactly
that. Builder: `scripts/prepare_rft_dc_first.py` (strict matches only, Jul-Aug capped at 1 list per prompt).

**Evidence** (Dec 17, 14:32-15:15) 757 train lists from 612 prompts (645 led by the model's own Deep Cut or gem; on
prompts the control also trained on, 48% lead with a different answer). Training 17 min, the control's config.

| Dev, 84 prompts, list, temp 0.7, 32 samples | valid@1 | Deep Cut+@1 | gem@1 |
|---|---|---|---|
| control `rft_clean657_it100_dev84` | 46.4% | 10.2% | 0.04% |
| `rft_dc_first_it100_dev84` | 51.8% [45.3, 58.6] | 9.6% [6.3, 13.5] | 0 |
| paired vs control | **+5.4 [1.0, 10.0]** | −0.6 [−4.1, 2.3] | |
| `rft_dc_first_it200_dev84` | 43.8% | 11.1% | 0 |
| paired vs control | −2.6 [−8.0, 2.8] | +0.9 [−2.6, 4.2] | |

40-miss audit of it100 (subagent): I 6 / W 15 / F 5 / A 14; invented 7.2% of guesses [3.4, 14.0] (control 5.4%),
invented-or-wrong 25.3% (control 30.8%); 47.5% of misses are real answers that fit, so true validity is ~75%.

**Decision** Not adopted under the pre-set rule: Deep Cut+@1 did not move. Round 2 made the first answer *safer*
(validity +5.4, CI excluding 0) rather than rarer: the lists lead with Deep Cuts the model samples most often (mean
7.7 of 16 samples), which teaches "say what you're sure of" more than "say something rare". Keep
`adapters/rft_dc_first_it100` as a validity-improved variant; the control stays the Wave 2 reference.
**Next idea** Lead lists with Deep Cuts the model sampled *rarely but validly* (1-3 of 16), to shift toward rarer
known answers.
