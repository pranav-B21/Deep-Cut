# Rejection sampling toward gems

Proposed 2026-12-12 · [Agent logbook](../logbook.md)

**Hypothesis** Training the model to write its own strongest accepted sample first can increase rare valid submissions.

**Expected effect** Improve gem rank and Deep Cut rate without reducing validity. Watch for repeated guesses and memorization.

**Cost** Training-prompt sampling, filtering, one adapter fit and dev evaluation. Measure accepted examples per GPU minute in the smoke test.

**Method** Sample only eligible training prompts. Weight accepted samples toward gems and Deep Cuts, then compare with the same model before tuning. Evaluate a single first answer at inference.

**Evidence** Earlier list fine-tuning motivates the proposal. Gem-weighted rejection sampling remains untested here.

**Next** Estimate the number and diversity of usable examples before training.
