# Dr. GRPO from the 7B list RFT adapter

Proposed 2026-12-13 · [Agent logbook](../logbook.md) · branch `grpo-7b`, worktree `.worktrees/grpo-7b`

Entry 008 (Dec 4) ran Dr. GRPO from the 1.5B list RFT adapter and listed "Dr. GRPO from
`adapters/q7b4_rft_list_it100` (same trainer settings) and val eval" as the next step. It was never run.
Requested by the human on 2026-12-13. This is an exception to `GOAL.md`, which defers RL until gem_recall@32
≥ 10% on train prompts and reserves val for promotion; the human asked for it, and val is used because the
warm-start adapter trained on dev prompts and the Dec 4 comparison is on val. Nothing is promoted from it.

**Evidence so far (val, 61 prompts, list format)**

| run | list max | game pts (5) | Deep Cut+ |
|---|---:|---:|---:|
| 1.5B list RFT (`rft_list_format_val`) | 32.2 | 36.2 | 5.1% |
| 1.5B Dr. GRPO (`dr_grpo_list_v1_val`) | 41.4 | 31.1 | 9.5% |
| 7B list RFT (`q7b4_rft_list_it100_val`) | 41.5 | 44.8 | 18.4% |

On 1.5B, Dr. GRPO raised list max (+9.2) and Deep Cut+ but lowered game score (−5.1, CIs overlap), with more
invalid slots per list (2.5 vs 1.7).

**Hypothesis** The same Dr. GRPO recipe improves the 7B's lists as it did the 1.5B's: higher list max and Deep
Cut+ rate than the 7B list RFT, without single-answer collapse.

**Expected effect** List max above 41.5 (point guess ~45-50); Deep Cut+ above 18.4%; game score flat or lower
(the 1.5B traded first-valid score for breadth); more invalid guesses per list. First-guess gem hits stay ~0.

**Decision rule (set before running)**
- List max and Deep Cut+ up, with game score and first-guess validity within 2 points of the 7B list RFT: RL helps
  at 7B; consider a reward that also pays for a valid first answer.
- Game score or first-guess validity down by more than 2 points: the 1.5B breadth-for-validity trade replicates;
  under `GOAL.md` (first answer is the submission) this recipe is not the way forward without reward changes.
- 61 prompts: report overlapping CIs as within noise.

**Method**
- `scripts/grpo_train.py` with every setting from `adapters/dr_grpo_list_v1/grpo_config.json` except model and
  warm start: `--algo dr_grpo --steps 300 --prompts-per-step 8 --group-size 8 --temp 1.0 --max-tokens 80
  --match-mode semi_strict --reward-mode convex --invalid-penalty 0.2 --duplicate-penalty 0.15
  --uniqueness-alpha 0.3 --kl-coef 0.02 --clip-low 0.8 --clip-high 1.28 --grad-clip 1.0 --learning-rate 1e-5
  --save-every 50 --seed 0`, model `mlx-community/Qwen2.5-7B-Instruct-4bit`, warm start
  `adapters/q7b4_rft_list_it100`, output `adapters/q7b4_dr_grpo_list_v1`. Train prompts only.
- Eval: `scripts/evaluate.py --name q7b4_dr_grpo_list_v1_val --style list --split val --samples 16 --temp 1.0`
  (default strict match and linear list reward, as in the table). Final checkpoint only; one val eval, appended to
  `results/LEDGER.jsonl`.
- Pipeline: `scripts/run_grpo_7b.sh` (waits for any other GPU job; queued after `sft-high-scale`).

**How the training worked** Not run. It would use the Dr. GRPO loop that produced
`dr_grpo_list_v1` ([plans/rl.md](../plans/rl.md#how-the-training-worked)): sample 8 lists per train prompt from the
current adapter, score each with the convex list reward, push each list by its reward minus the group mean, and
take one update per 8 prompts with a KL penalty to the 7B list RFT adapter.

**Cost** The 1.5B run took 12 min. 7B rollouts are ~4-6x slower (7B list eval 291 s vs 76 s), so ~1-1.5 h of
training plus ~5 min eval.

**Status 2026-12-13: on hold.** The human deferred this run to the 24/7 runner, to be taken up under
`GOAL.md`'s RL gate (agenda item 6: RL only after gem_recall@32 ≥ 10% on train prompts). Not run;
`scripts/run_grpo_7b.sh` is kept for reference.

**Evidence** None yet.

**Next** Wait for the runner to reach `GOAL.md` agenda item 6.
