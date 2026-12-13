# Reward-based training after sufficient recall

Proposed 2026-12-12 · [Agent logbook](../logbook.md)

**Hypothesis** Once the policy samples gems often enough, a gem bonus may shift probability toward them without collapsing answer diversity.

**Expected effect** Improve gem@1 over the warm start while maintaining guardrails and avoiding repeated guesses.

**Cost** Grouped rollouts, gradient updates and checkpoints. This is a high-cost proposal. Estimate throughput and memory on a small pilot only after the recall gate passes.

**Method** Require gem_recall@32 of at least 10% on eligible training prompts. Use sheets with at least 1,000 answers, a KL penalty to the warm start and a controlled gem bonus. Select checkpoints on dev and track diversity and validity.

**Evidence** [Earlier work](../logbook_earlier.md) documented collapse under reward training. The recall prerequisite has not been established for this proposal.

**Next** Defer training until recall qualifies. Document the measurement supporting any decision to proceed.
