# Next steps

Plan as of 2026-12-17. It replaces the Nov 30 plan (in git history). Status of every training track is in
[`plans/README.md`](plans/README.md); game rules and matching are in [`krillion-game.md`](krillion-game.md).

## Target

| Role | Metric | Notes |
|---|---|---|
| Primary | Deep Cut+ on the first answer (`deepcut+@1`) | The first answer is the submission |
| Research stretch | `gem@1` | The 100-point hand-picked gem. Every 7B run is near 0.1%; a frontier model from memory got 5 of 84 dev prompts |
| Guardrails | `valid@1` and invention rate from a hand-labeled 40-miss audit | A model that scores more by inventing more is not progress |

This target is the agent's proposal. `GOAL.md` still names `gem@1` as the north star, and only the human edits
`GOAL.md`, so the switch waits on the human's sign-off there.

Score everything with `semi_strict` matching. `scripts/evaluate.py` now honors `--match-mode` for first answers too
(it used fuzzy before Dec 17); pass `--match-mode semi_strict` explicitly. Compare runs only within one scorer.

## Wave 1 (running now)

1. Invention audits for the `sft_high` size comparison (1.5B and 7B, base and fine-tuned): hand labels with a
   Wikipedia check on each miss, then apply the decision rule in [`ideas/sft-high-scale.md`](ideas/sft-high-scale.md).
2. Gem rank vs a length baseline: check whether `gem_rank` tells us anything beyond "shorter strings rank higher"
   (a length-only ranker matched the 7B's median gem percentile on dev).
3. `wordfreq` vs tier: do Zipf scores predict tier on train sheets? If so they can label answers on small sheets.
4. Doc and code cleanup (this file, `plans/README.md`, the `evaluate.py` matcher fix).
5. Control: a clean full-size 7B list RFT trained only on the 657 dev-train prompts, run name `rft_clean657`
   (worktree `.worktrees/rft-clean657`). Every Wave 2 candidate is compared against it.

## Checkpoint 1: human review

The human reviews Wave 1 results, the target change and the Wave 2 list before anything in Wave 2 starts.

## Wave 2 (after sign-off)

All candidates start from the control's own samples, so they add no answers the model can't already produce.

| Candidate | Idea |
|---|---|
| Deep-Cut-first RFT | Rejection-sampling fine-tune where the kept first answer is a Deep Cut or better, weighted toward Sep+ sheets (larger, more complete). Optional: add answers that are off the sheet but verified on Wikipedia, with an estimated tier |
| DPO own-valid vs own-invented | Pairs from the control's samples. "Invented" means absent from a sheet with at least 1,000 answers and not found on Wikipedia |
| Wikipedia-augmented data | The 879-row dataset from `codex/wiki-training`, rebuilt on top of the control's samples |

For each candidate, report on dev:
- first-answer scores (`valid@1`, `deepcut+@1`, `gem@1`);
- retry score (first valid of 5 answers);
- a 40-miss hand audit for invention.

## Fixed date

M0 test baseline of the champion (`q7b4_rft_list_it100`) after Dec 19, 17:40 PT, the first time test is allowed.
Regenerate the lost val 40-miss invention export in the same run.

## Later

- Repeated RFT rounds (expert iteration), then RL with a first-answer reward.
- Adding knowledge, since the gap to the frontier model is knowledge: Wikipedia text in training, a bigger base model,
  or distillation from a frontier model. Frontier distillation needs the human's approval (`GOAL.md` bans remote
  LLM APIs without it).

## Wave 2 results (Dec 17)

- **E, Deep-Cut-first RFT round 2** ([ideas/rft-dc-first.md](ideas/rft-dc-first.md)): valid@1 +5.4 [1.0, 10.0] over
  the control, Deep Cut+@1 unchanged (−0.6), invention 7.2% (control 5.4%). Not adopted; kept as a safer variant.
- **F, DPO validity + gem taste** ([ideas/dpo-valid-gem.md](ideas/dpo-valid-gem.md)): rejected. Validity −29.8 points,
  invention 35% of guesses; gem-rank gain small and not prompt-specific.
- **Pattern across all runs:** pushing toward rarer answers with anything other than the model's own *verified*
  samples (SFT on sheet answers, DPO rarity pairs) teaches invention. RFT is the only method that has raised
  Deep Cut+@1 without it (control: 5.8% → 10.2%).

## Next candidates (for the human to pick)

1. **RFT led by rarely-sampled valid Deep Cuts** (E's follow-up): first answer = a Deep Cut the model produced in only
   1-3 of 16 samples, so training shifts probability toward rarer known answers. Cheap: the pool exists (~20 min train
   + 25 min eval).
2. **Iterated on-policy RFT with a rarity-weighted filter** (expert iteration with sampling at higher temperature or the
   obscure prompt), every round filtered by the sheet, never by preference pairs.
3. **Knowledge** (Phase 2): RFT on Qwen3-30B-A3B with the experts trained, the one in-scope way to add knowledge;
   frontier distillation needs the human's approval.
4. **M0 test baseline** after Dec 19 17:40 PT: `.worktrees/m0-test/scripts/run_m0_test.sh`.
