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
