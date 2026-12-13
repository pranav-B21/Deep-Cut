# Train on gem preferences

Proposed 2026-12-12 · [Agent logbook](../logbook.md)

**Hypothesis** Comparing a gem with a less valuable accepted answer to the same prompt may teach the model which rare answers the game rewards.

**Expected effect** Higher gem@1 or better gem rank on dev with no increase in invented answers.

**Cost** CPU pair construction, a small adapter pilot and a paired evaluation. Estimate GPU time from a short training sample and retain the baseline.

**Method** Build editorial training pairs excluding dev, val and test. Compare gem versus Deep Cut, then consider validity-preserving pairs. Restrict penalties for unlisted answers to sheets with at least 1,000 answers. Compare the tuned and unchanged models under identical generation settings.

**Evidence** [Historical entry 013](../logbook_earlier.md) found few sampled gems and uneven training-sheet coverage. The preference experiment is pending.

**Next** Audit pair counts, split boundaries and label quality before the pilot.
