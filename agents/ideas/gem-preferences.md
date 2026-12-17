# Train on gem preferences

Proposed 2026-12-12 · [Agent logbook](../logbook.md)

**Hypothesis** Comparing a gem with a less valuable accepted answer to the same prompt may teach the model which rare answers the game rewards.

**Expected effect** Higher gem@1 or better gem rank on dev with no increase in invented answers.

**Cost** CPU pair construction, a small adapter pilot and a paired evaluation. Estimate GPU time from a short training sample and retain the baseline.

**Method** Build editorial training pairs excluding dev, val and test. Compare gem versus Deep Cut, then consider validity-preserving pairs. Restrict penalties for unlisted answers to sheets with at least 1,000 answers. Compare the tuned and unchanged models under identical generation settings.

**How the training worked** DPO with an SFT anchor (`scripts/dpo_train.py`,
[plans/preference-tuning.md](../plans/preference-tuning.md#how-the-training-worked)). Each pair is two accepted
answers to one prompt, such as a gem over a Deep Cut. The loss raises the chosen answer's log-probability relative
to the rejected one, both measured against the frozen starting model (beta 0.1), plus 0.15 × the SFT loss on the
chosen answer. The first full run, `dpo_q30b_gem_v1`, trained a rank-16 adapter on Qwen3-30B-A3B's attention and
expert-router layers for 80 steps (peak lr 2e-5, about 1 hour) on the 8,620 gem-prompt pairs.

**Evidence** [Historical entry 013](../logbook.md) found few sampled gems and uneven training-sheet coverage. The preference experiment is pending.

**Next** Audit pair counts, split boundaries and label quality before the pilot.
