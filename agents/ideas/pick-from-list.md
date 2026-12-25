# Train the model to pick from its own list of 8 (`pick8`)

Proposed 2026-12-25 · [Agent logbook](../logbook.md) · Pieces 3 and 4 of [pick-best-answer.md](../plans/pick-best-answer.md) ·
**Status: built, not run**

**Question** Does a model that first writes 8 candidates submit a Deep Cut more often than a model trained to give the same
answers directly?

**Hypothesis** Yes. One `rft_dc_first` list of 8 holds a Deep Cut on 31.0% of dev prompts, against 13.1% for its first answer
([pick-best-coverage.md](pick-best-coverage.md)). `pick_v1` showed a small ability to choose, but its lists had 3 candidates and
almost never a wrong one ([choice-signals.md](choice-signals.md)).

**Expected effect** Pick minus Direct on `deepcut+@1`: +1 to +3 points. The best simple rule found so far gains about 2, so a
clear pass is less likely than a null. Acceptance should move first. 84 prompts can't resolve 1 or 2 points: `pick_v1`'s interval
was about ±2.

**Method** `scripts/prepare_pick.py`, `scripts/run_pick8.sh`, `scripts/score_pick.py`.

1. **Halves.** The 657 dev-train prompts are split in two. Prompts whose sheets share at least half of the smaller sheet stay in
   the same half.
2. **Fold models.** One LoRA per half: the `rft_dc_first` builder, pool and config on that half's prompts, 100 steps. That is about
   two passes over a half, against one for `rft_dc_first_it100`. The source pool came from a model trained on both halves, but each
   half only gets answers to its own prompts.
3. **Lists.** Each fold model writes 16 lists of 8 at temp 1.0 for the half it never saw. The builder refuses any other pool.
4. **Examples.** One sampled list makes one example in each arm:

   | Arm | System prompt | Output |
   |---|---|---|
   | Direct | list of up to 5 | pick, then up to 4 fallbacks |
   | Pick | `pick` | the whole list in shuffled order in `<think>`, then the identical submission |

   - **Pick:** best tier; ties go to the lowest word frequency among answers seen in at least 4 of the 16 lists, else the most
     repeated. **Fallbacks:** the other accepted candidates, most repeated first.
   - Up to 3 lists per prompt, each with a different pick, 1 for July and August (small sheets). Lists need 5 distinct candidates
     and at least one accepted. Lists with a Deep Cut go first, so both arms see more Deep Cuts than an average list holds.
   - Off-sheet candidates are shown but never submitted. On small sheets some of them are right answers the sheet lacks.
5. **Training.** Both arms start from the untouched 7B with `configs/lora_7b4_pick.yaml`, which is `rft_dc_first`'s config with room
   for longer examples. **One checkpoint, fixed now:** the last step, at one pass over the data (examples / 8, to the nearest 50).
6. **Evaluation.** Dev, 84 prompts, temp 0.7, 32 samples, `semi_strict`. Also greedy, one prompt at a time for latency, and both
   arms against `rft_dc_first`. Then a 40-miss audit of each arm.

**Decision rule, set before running**

- **Pass (gate 4):** at temp 0.7, Pick minus Direct on `deepcut+@1` has a paired 95% interval above 0, `valid@1` is at most 2 points
  lower, and the audit doesn't show Pick inventing more. A Pick that beats Direct but not `rft_dc_first` is a result about method,
  not a better model, and is reported that way.
- **Train the Check arm** only if Pick fails while its candidates hold a Deep Cut at least 10 points more often than Direct submits
  one, and it submits one no more often than a random pick from its list (interval includes 0).
- **Otherwise** stop and report. If only `retry_points` improves, keep the fallback order without the trace.
- Greedy and comparisons with `rft_dc_first` are secondary and can't turn a fail into a pass.

**Cost** About 3 hours of GPU time, estimated from earlier runs: two fold trainings 20 min, lists 70 min, two arms 45 min, evaluation
45 min. `bash scripts/run_pick8.sh smoke` runs every step at tiny size first and times it.

**Checked without the 7B** The runner ran from start to finish in the cloud on made-up sheets with a tiny random model and the real
tokenizer. The sampled lists were replaced by made-up ones for the later steps, because a random model writes nothing accepted.
A Pick example of 8 five-word answers is about 240 tokens, and the runner stops if any example is cut off.

```bash
bash scripts/run_pick8.sh smoke
bash scripts/run_pick8.sh
```
