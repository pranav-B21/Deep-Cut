# Compare model sizes

Proposed 2026-12-12 · [Agent logbook](../logbook.md)

**Hypothesis** A larger open model may know more obscure valid answers and produce the designated gem more often.

**Expected effect** Higher gem_recall@32 and better gem ranks than the 7B baseline without violating first-answer guardrails or the 20-second budget.

**Cost** One model at a time. Measure peak memory, storage and seconds per prompt on four examples before budgeting a dev comparison.

**Method** Compare available checkpoints with identical prompts, candidate sets, seeds, decoding settings and matcher. Use paired prompt-level intervals. Record generated first-guess hits, validity, Deep Cut rate, invention audits and latency alongside rank.

**Evidence** The [earlier adapter summary](../../results/q7b4_rft_list_it100_val.summary.json) provides context. The controlled size comparison is pending.

**Next** Verify the [M0 instruments](gem-rank.md) first. Reject oversized candidates before fine-tuning.
