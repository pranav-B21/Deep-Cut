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
