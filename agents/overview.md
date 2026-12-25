# krillion-bot: project overview

State as of 2026-12-12. A map for a human reader. The detailed record lives in
`agents/logbook.md` (numbered entries 001-015, then dated entries from Dec 12).
Plans and experiments grouped by training type (as of Dec 13): [`plans/README.md`](plans/README.md).

## 1. The goal

Fine-tune a local open-weight model so that the first answer it gives to a Krillion prompt is that prompt's
100-point "One in a Krillion" gem. The capability has to live in the weights: no tools, retrieval, API calls,
rerankers or best-of-N at inference. Guardrails are that validity, Deep Cut rate and invention must not get
worse. `GOAL.md` sets the bar at gem@1 ≥ 5% on test (stretch 10%) and lays out milestones M0 to M3.

The goal has moved twice. It started as "rarer valid answers" (Nov 30), became "a better list of guesses" with
RL and tools (Dec 1-4), briefly became "learn the game day by day" on branch `goal-learn-game` (Dec 7), and was
restated on Dec 12 as the gem-in-the-weights goal above. Work from the earlier phases still sits in the repo.

## 2. Facts about the game and data that shape everything

Summary only. Sources, measurements and open questions are in [krillion-game.md](krillion-game.md).

| fact | consequence |
|---|---|
| Tiers are editorial. Each prompt has one designated gem, picked as a satisfying or funny find, not just the rarest answer. | Gems need knowledge plus taste. Word frequency, length and small embeddings don't find them (entry 013). |
| About 96.5% of accepted answers on held-out sheets are Deep Cut (85). | Any obscure valid answer scores 85. A gem is worth only 15 more, so Deep Cut rate drives game score. |
| Official tiers exist only Jul 16 to Nov 30, 2026. From Dec 1 the dataset has `source: popularity` rows with tiers derived from player counts. | Gem labels are finite. Test (Nov 11-30, 128 prompts, 137 gems) is the only gem-labeled held-out set and can't be refreshed. |
| Early train sheets are partial (median 58 answers in July, 589 in October). | A real answer missing from a small sheet isn't proof it's invalid. Penalties for "not on sheet" only use sheets with ≥1,000 answers. |
| Splits are by date: train 755 prompts (Jul 16-Oct 31), val 61 (Nov 1-10), test 128 (Nov 11-30). A dev split of 84 prompts (Oct 18-31) was carved out of train on Dec 12. | Iterate on dev, promote on val, touch test at most once a week. |

## 3. What has been done

| when | who | what | outcome |
|---|---|---|---|
| Nov 30 | Cursor | LoRA SFT of Qwen2.5-1.5B on sheet answers (`sft_all`, `sft_high`) | Rarer valid answers, but valid rate fell from 51% to 13-18% and ~61% of `sft_high` guesses were invented. No score gain. |
| Dec 1 | Claude Code | Review, docs, logbook | Found ~0 gem hits everywhere and a matcher false positive ("Bubu Chicken" matched "Hulu chicken"). |
| Dec 1-3 | Codex | Rejection-sampling fine-tune (RFT: train on the model's own valid samples), list format, first GRPO | RFT kept validity (57.5% on test). List-format RFT gave the best 1.5B lists. The first GRPO collapsed to one common guess per completion. |
| Dec 4 | Claude Code | 7B base and a 7B list RFT (`q7b4_rft_list_it100`), list parser fix | Best model so far (table below). Overfits after 100 training iterations. Evaluated on val only. |
| Dec 4 | Cursor | Optimized RL plan (now [`plans/rl.md`](plans/rl.md) and [`plans/wiki-tool-agent.md`](plans/wiki-tool-agent.md)); stricter `semi_strict` matcher; Dr. GRPO with KL, clipping and multi-prompt batches; Wikipedia tool agent | Dr. GRPO from the 1.5B list RFT matched the 7B on list max without collapsing. The tool agent works, but tools at inference are now out of scope. |
| Dec 7-12 | Claude Code, branch `goal-learn-game` | Knowledge base from past days plus a player that re-ranks the 7B's candidates; walk-forward replay | Beat the model's own ordering on val (+13 to +17 pts), only +3 (not significant) on test. Uses scaffolding, so it doesn't fit the current goal. |
| Dec 12 | Claude Code | Review against the restated goal; gem probe | 2 gem guesses in 65,399 across all runs. The bottleneck is generating gems at all. Wrote the M0 to M3 plan that became `GOAL.md`. |
| Dec 12 | Codex | Hourly autonomous runner (`scripts/iterate.py`), dev split, clean control adapter, release packaging | Runner is installed and running. Clean control on dev: base valid@1 46%, pilot 49%, Deep Cut+ 8% vs 4%, gem@1 0 for both. No improvement shown. |

## 4. Where the numbers stand

Best model: `mlx-community/Qwen2.5-7B-Instruct-4bit` + `adapters/q7b4_rft_list_it100`. Val, 61 prompts, list format:

| | 1.5B base | 1.5B list RFT | 7B base | 7B list RFT |
|---|---|---|---|---|
| best guess in list (pts) | 13.4 | 32.2 | 34.3 | 41.5 [36.5, 46.4] |
| game pts (first valid of 5) | 29.8 | 36.2 | 33.1 | 44.8 [37.5, 52.1] |
| greedy pts | 19.4 | 17.2 | 18.9 | 31.9 [24.4, 39.5] |
| gem hits | 0 | 0 | 0 | 0 |

Caveats: its checkpoint was picked by val loss, it has never been run on test, and 36 of its training prompts
are now in the dev split, so its dev scores are contaminated. Under the new first-answer metrics no model has
produced a gem.

## 5. What is running right now

As of Dec 13, 15:00:
- Codex runner: installed and **paused** since 12:19 Dec 13. When resumed, its next task is the `GOAL.md` item 2
  feasibility gate (bigger base models' gem recall and rank on dev). Controls:
  `.venv/bin/python scripts/iterate.py status | pause | resume | uninstall`.
- `sft-high-scale` (1.5B vs 7B after `sft_high`): finished 02:03 Dec 14, nothing running. Valid fell from 44.9% to
  8.5% (1.5B) and from 61.2% to 15.3% (7B); the 7B's game score rose from 18.5 to 34.3. Invention audit pending
  ([ideas/sft-high-scale.md](ideas/sft-high-scale.md)).
- `grpo-7b`: on hold, not run.
- Only one GPU job at a time. Check `pgrep -fl "mlx_lm|evaluate.py|dev_control|gem_rank|dpo_train|grpo_train"`
  before launching; concurrent jobs have caused Metal out-of-memory errors and slow each other down.

## 6. Branches and worktrees

| branch | where | what |
|---|---|---|
| `main` | | Initial SFT experiment plus the merged RL pipeline (PR #1) |
| `rl-plan-optimized` | | Consolidated base (`c3c9092`, Dec 13): M0 tools, DPO tools, agent docs |
| `planning` | main checkout | Docs and plans on top of `c3c9092` (`417e532`) |
| `sft-high-scale` | `.worktrees/sft-high-scale` | 1.5B vs 7B invention after `sft_high` (uncommitted: configs, scripts, idea note) |
| `grpo-7b` | `.worktrees/grpo-7b` | 7B Dr. GRPO, on hold (uncommitted: idea note, run script) |
| `codex/wiki-training` | `.worktrees/wiki-training` | Another session's Wikipedia training-data work |
| `codex/gem-goal`, `codex/krillion-20261212-195931-e8b05968` | removed Dec 13 | M0 work; no commits of their own, artifacts copied into `c3c9092` |
| `goal-learn-game` | removed Dec 13 (branch kept) | Knowledge-base player. Out of scope under the current goal |
| `finetune-rarity-experiment`, `rl-pipeline` | | Older branches |

## 7. What code to read, in order

Core (about 400 lines, read these first):

1. `krillion/data.py:18` `Sheet` and `load_sheets`; `make_splits` at `:42` builds the date splits and drops near-duplicate prompts.
2. `krillion/match.py:55` `SheetMatcher`. It decides what counts as valid. Read `lookup` at `:80` and the `semi_strict` mode used by all gem metrics.
3. `krillion/prompts.py` covers system prompts, `list_messages` at `:29` and `parse_final_list` at `:38`, which turns model output into guesses.
4. `krillion/reward.py:52` `score_list` is the list reward shared by eval and RL.

How the best model was made:

5. `scripts/prepare_rft.py` samples from the model and keeps answers that are on the sheet (rejection sampling).
6. `scripts/prepare_list_rft.py` turns those into ranked lists for list training.
7. `configs/lora_7b4_list.yaml` holds the 7B LoRA settings.
8. `scripts/evaluate.py:90` is the main eval harness (samples, bootstrap CIs, list and legacy metrics); `scripts/compare.py` prints runs side by side.

The current M0 harness (uncommitted, in the main checkout):

9. `scripts/prepare_dev.py` rebuilds the 84-prompt dev split; `scripts/audit_training.py` checks training files for dev/val/test leakage.
10. `scripts/dev_control.py` runs first-answer evals (gem@1, valid@1, Deep Cut+@1, recall@32) with paired comparisons.
11. `scripts/gem_rank.py` exists only in the runner's experiment worktree so far.

Deferred until gems show up in samples:

12. `krillion/rl.py` and `scripts/grpo_train.py` (Dr. GRPO, KL, group filtering).

Out of scope under the current goal:

13. `krillion/tools.py`, `krillion/agent_env.py`, `scripts/eval_agent.py` (Wikipedia agent).

Process docs:

14. `agents/krillion-game.md` is the reference for the game's rules, tiers, matching and dataset facts.
15. `GOAL.md` is the standing objective and rules (human-edited only); `scripts/iteration_goal.md` is the brief each Codex session gets; `agents/release.md` covers packaging.

## 8. Known loose ends

- The README "Status" section and results table still describe Dec 1.
- Fixed Dec 17: `CLAUDE.md` said tiers come from player counts. It now matches `GOAL.md` and points to
  [krillion-game.md](krillion-game.md).
- `agents/next_steps.md` still describes the Nov 30 plan.
- The main checkout has many uncommitted changes, and the Codex runner branches its experiments from the committed tip of `rl-plan-optimized`, so uncommitted files reach it only if they are copied in.
