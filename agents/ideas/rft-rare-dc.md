# RFT led by rarely sampled Deep Cuts (`rft_rare_dc`)

**Why** Wave 2 E ([rft-dc-first.md](rft-dc-first.md)) led every list with the Deep Cut the control sampled most often
(mean 7.7 of 16 samples) and made the first answer safer (valid@1 +5.4) but not rarer (Deep Cut+@1 −0.6).

**Hypothesis** Leading lists with Deep Cuts the control produced only 1-3 times in 16 samples (known but rarely
chosen) shifts first-answer probability toward rarer answers the model can still verify, raising Deep Cut+@1 without
the invention that rarity pressure caused in SFT and DPO, because every target is the model's own verified sample.

**Expected effect** Against the control on dev (paired): Deep Cut+@1 +2 to +5 points; valid@1 within 2 points;
invented@1 ≤ ~8%.

**Method** Same pool, builder and training as E, with `--prefer rare --rare-max 3` (gems still first; Deep Cuts
produced ≤ 3 times picked at random, else the least produced). 757 train lists; mean first-answer sample count 4.8 (E:
7.7). Training `configs/lora_7b4_rft_clean657.yaml`, 200 iters; eval it100 and it200 with `dev_control.py` (list,
temp 0.7, 32 samples) paired against `rft_clean657_it100_dev84`; 40-miss audit on the better checkpoint.

**Decision rule** Adopt as the new control if Deep Cut+@1 beats the control with a paired CI excluding 0 and valid@1
is at most 2 points lower.

**Cost** ~17 min training, ~25 min evals.

## Result (Dec 18): not adopted

Dev, 84 prompts, list format, temp 0.7, 32 samples, paired against the control `rft_clean657_it100_dev84`
(valid@1 46.4%, Deep Cut+@1 10.2%):

| run | valid@1 | Deep Cut+@1 | gem@1 |
|---|---|---|---|
| `rft_rare_dc_it100_dev84` | 50.4% (+4.0 [−1.2, +9.3]) | 10.5% (+0.3 [−3.2, +3.2]) | 0.0% |
| `rft_rare_dc_it200_dev84` | 46.5% (+0.1 [−6.1, +5.9]) | 11.5% (+1.3 [−2.9, +5.2]) | 0.0% |

Deep Cut+@1 doesn't move, so the decision rule fails; no audit was run. Like E, leading with a different self-sampled
Deep Cut changes which answer comes first in training but not how rare the first answer is at test time. Choosing
among the model's own samples has now been tried three ways (control, most-produced Deep Cut first, rarely produced
Deep Cut first) and Deep Cut+@1 stays at 10-12%. The model's own samples have run out of room; new knowledge is the
next lever ([distillation](../plans/distillation.md)).

## Decoding check (same branch, no training)

Same dev prompts, paired against the control at temp 0.7. Greedy is one sample per prompt (no CI from sampling, only
over prompts); temp 1.0 is 32 samples.

| run | valid@1 | Deep Cut+@1 |
|---|---|---|
| `ctrl_greedy_dev84` (control, greedy) | 56.0% (+9.6 [+4.2, +15.0]) | 11.9% (+1.7 [−2.3, +6.5]) |
| `ctrl_t10_dev84` (control, temp 1.0) | 37.5% (−8.9 [−11.7, −6.2]) | 8.7% (−1.5 [−3.2, +0.2]) |
| `dcfirst_greedy_dev84` (E, greedy) | **63.1% (+16.7 [+8.4, +25.1])** | 13.1% (+2.9 [−2.8, +8.8]) |
| `dcfirst_t10_dev84` (E, temp 1.0) | 43.0% (−3.4 [−8.4, +1.8]) | 8.4% (−1.7 [−5.1, +0.9]) |

**Conclusions.** Greedy decoding is a large, free validity gain: E at greedy is +16.7 points valid@1 over the control
at temp 0.7, the largest validity gain in the project, with Deep Cut+@1 not lower. Higher temperature lowers both,
so sampling noise is the cause, not lost rarity. The game is one shot, so the deployment should decode greedily
(`GOAL.md` lets it choose its decoding). E's RFT gain (more valid first answers) shows clearly under greedy.
**Next:** report greedy alongside temp 0.7 for every candidate (distillation A/B included), and consider E + greedy as
the M1 candidate for val. Invention at greedy has not been audited yet.
