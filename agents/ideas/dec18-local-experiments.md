# Experiments from Dec 18 that were only on the Mac

Read on Dec 25 from the worktrees in `~/Documents/GitHub/krillion-bot/.worktrees`, so later work doesn't repeat them. None of
these branches is on GitHub; the full notes and results are still only there. Numbers are copied from their notes and
ledgers, not recomputed. All use dev (84 prompts), one run each. The control is `rft_clean657_it100` at temp 0.7: valid@1
46.4, Deep Cut+@1 10.2.

| Worktree and note | What it tested | State | Deep Cut+@1 against the control, points | Takeaway |
|---|---|---|---|---|
| `distill-opus`, `distill-opus.md` and `plans/distillation.md` | Training on Claude Opus 5.5 answers checked against train sheets. A: all of them. B: only those the 7B finds plausible | **Finished.** Adapters and results for both, at 100 and 200 steps | A −1.2 [−4.9, 2.1] and +0.1 [−3.4, 3.2]; B −1.7 [−5.3, 1.3] and −0.8 [−4.0, 2.1] | No gain, and none at greedy. But A reached a Deep Cut in 32 samples on 54 prompts against 40 (+16.7 [4.8, 27.4]) |
| `krill-pick`, `pick.md` | List 3 candidates, then pick one | **Trained and scored**; misses not audited | pick −1.3 [−4.8, 1.9]; check −2.0 [−5.5, 1.0]; direct −1.0 [−4.3, 1.9] | No gain; details in [choice-signals.md](choice-signals.md) |
| `krill-decode`, `decode-minp.md` | Min-p sampling at temp 0.7 and 1.0 (no training) | **All four settings run**; no write-up of the grid or fresh-seed check found | temp 0.7, min-p 0.07: +1.4 [0.0, 3.0], valid@1 +4.4 [2.4, 6.5]. The other three: −0.4 to +0.4 | A lead, and the best of four, so it needs a fresh seed. Greedy's validity gain is larger (+9.6) |
| `krill-hybrid`, `gap-distill.md` | Give a teacher answer only where the 7B never found a Deep Cut (84 of 766 examples; dataset `pick_gap_v1`) | Data built, **not trained** | - | Its parent, `pick_v1`, showed no gain |
| `krill-fit`, `constraint-fit.md` | Learn the prompt's rule from right against real-but-wrong pairs (`fit_v1`) | Data built, **not trained** | - | Aimed at the most common repeated mistake |
| `krill-valid`, `dpo-valid-only.md` | Preference tuning on validity alone | Data built (20 pairs on 14 prompts), **not trained** | - | Its own note says 20 pairs can't support a general claim |
| `krill-explore`, `explore-pool.md` | Whether asking for subcategories or probabilities yields more new Deep Cuts when sampling | Script and tests written, **no results found** | - | Closest to the candidate-coverage question |
| `krill-family`, `model-family.md` | Untouched Llama 3 8B against Qwen 7B | Model converted, **no dev results found** | - | Asks whether another family knows different rare facts |

"Not trained" means no adapter under that name in the main `adapters/` folder and no results in the worktree. The other
worktrees belong to experiments already described in the logbook or on GitHub, and weren't opened.

**For the plan:** teacher answers widened what the 7B can reach without changing what it says first. That fits the pick plan: the
wider candidates exist, and the choosing step is missing. Sampling candidates from `distill_a_it100` instead of the control
is an untested way to raise coverage. Its 54 prompts are coverage over 32 separate samples, not one list, and it reached
31 of them only once or twice.
