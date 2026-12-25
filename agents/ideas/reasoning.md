# Short reasoning traces

Proposed 2026-12-12 · [Agent logbook](../logbook.md)

**Hypothesis** Brief internal reasoning may help the model discard common guesses and identify a real, surprising answer.

**Expected effect** Improve gem@1 or Deep Cut rate while preserving validity and staying within 20 seconds per prompt.

**Cost** Extra generated tokens during data collection and inference. Time four examples before allocating a training run.

**Method** Build short traces on eligible training prompts, retaining traces that lead to accepted high-tier answers. Compare with direct generation on dev. Verify that reasoning text cannot be parsed as a submission.

**Evidence** This proposal has no new measurements.

**Next** Establish a token budget and test the first-answer parser before collecting traces.
