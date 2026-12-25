# Steering vector toward gems

Proposed 2026-12-13 · [Agent logbook](../logbook.md) · [Plan](../plans/steering-vector.md)

**Hypothesis** The 7B's residual stream has a direction that separates gems from Deep Cuts on the same sheet, and adding it during generation raises the gem's log-probability without lowering validity.

**Expected effect** A linear probe on the 7B's activations ranks gems better than log-probability on held-out dev-train prompts; a steered model then improves dev gem rank over the unsteered gem prompt (median percentile 34.6%) with valid@1 within 2 points of 41.1%.

**Cost** About 10 GPU minutes to extract activations for 17,000 answers, a CPU probe, about an hour for the steering sweep and 25 minutes per final dev run.

**Method** Probe first (Stage 0 of the plan). Vectors from 557 dev-train prompts, layer and scale chosen on the other 100, one final paired comparison on dev. Not on the `GOAL.md` agenda; ask the human before running and before treating a steered model as a deliverable.

**Evidence** None yet.

**Next** Get the human's go-ahead, then run Stage 0 when the GPU is free.
