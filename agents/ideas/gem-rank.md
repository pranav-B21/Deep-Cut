# M0 instruments and gem rank

Proposed 2026-12-12 · [Agent logbook](../logbook.md) · [Protocol](../../GOAL.md)

**Hypothesis** The model may assign the designated gem a higher likelihood than a typical accepted answer even when a first-guess hit is too rare to measure reliably.

**Expected effect** A reproducible percentile above chance would provide a signal for comparing recipes. Instrumentation alone should leave generation unchanged.

**Cost** Start with CPU fixtures and four GPU prompts. Scoring up to 2,000 distractors per prompt is likely to dominate runtime. Measure throughput before estimating the full run.

**Method** Build the dev split without changing the frozen splits. Verify gem@1, gem_recall@32 and guardrails using the prescribed matcher. Score gems and fixed-seed same-sheet alternatives by total log probability in first-answer format with thinking disabled. Report median gem percentile, estimated recall at 10 and 100, and MRR. Test ties, multiple gems and prompt weighting. Log evaluations and measure the M0 champion under the protocol.

**Evidence** The historical 7B run had zero first-guess gem hits. The M0 measurements remain pending.

**Next** Validate the harness with synthetic fixtures, then run a four-prompt smoke test before dev.
