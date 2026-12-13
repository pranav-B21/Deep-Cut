# Plans and experiments by training type

As of 2026-12-13. Each doc below covers one kind of training (or model work). It has the plan we wrote for it,
every experiment we ran with run names and numbers, what we learned, and what is planned but not yet run.

The sources are `agents/logbook.md` (entries 001-015, then dated entries from Dec 12), the Codex
experiment record `agents/ideas/20261212-195931-e8b05968.md`, the `goal-learn-game` branch logbook (entries
011-013), `results/LEDGER.jsonl` and the committed `results/*.summary.json` files.

| Training type | Models | Best result so far | Status | Doc |
|---|---|---|---|---|
| Base models and prompting (no training) | Qwen2.5-1.5B, Qwen2.5-7B-4bit | 7B obscure prompt: 32.2 game pts on val | Baseline for every track. Larger models not yet measured | [base-models.md](base-models.md) |
| SFT on sheet answers | 1.5B | `sft_high`: 69 pts per valid guess, but 13% valid and ~61% invented | Done, negative. 1.5B vs 7B repeat set up Dec 13, not yet run | [sft.md](sft.md) |
| Rejection-sampling fine-tune (RFT) | 1.5B, 7B-4bit | `q7b4_rft_list_it100`: 44.8 game pts on val, the best model | Best recipe. Gem-weighted RFT and reasoning traces planned | [rejection-sampling.md](rejection-sampling.md) |
| Preference tuning (DPO, SimPO) | 7B-4bit | Pairs built, 5-step smoke adapter only | Active (started Dec 13) | [preference-tuning.md](preference-tuning.md) |
| Reinforcement learning (GRPO, Dr. GRPO) | 1.5B | `dr_grpo_list_v1`: list max 41.4 on val, no collapse | Paused until `gem_recall@32` reaches 10% | [rl.md](rl.md) |
| Tool and retrieval agent | 7B-4bit | 39.7 list max on 16 val prompts | Out of scope (no tools at inference) | [tool-agent.md](tool-agent.md) |
| Knowledge-base player | 7B list RFT + knowledge base | +3.0 pts over model order on test, within noise | Out of scope; code only on branch `goal-learn-game` | [knowledge-base-player.md](knowledge-base-player.md) |
| Evaluation and M0 instruments | all | Dev split, first-answer metrics, gem rank, ledger | M0 incomplete; test locked until after Dec 19 17:40 PT | [evaluation.md](evaluation.md) |

Never started: a steering vector toward rare answers, a few-shot terse-prompt baseline, the hot/cold typing
assistant, and any model larger than 7B. They are listed under "Not yet run" in [base-models.md](base-models.md).

## Gem results in one line

No model has produced the 100-point gem on clean held-out prompts at a usable rate. Before Dec 12, all runs
together had 2 gem guesses in 65,399. On dev, the untouched 7B with the gem prompt produced 3 gems in 2,688 draws
(`q7b_base_gem_dev84`, gem@1 0.11% [0, 0.33]). The only higher rate (`k62_hist84`, 0.86%) came from one prompt
that was in that adapter's training data.

## How this relates to other docs

- `GOAL.md` is the standing goal and rules. Only the human edits it.
- `agents/ideas/` holds per-idea experiment records, which the Codex runner and `CLAUDE.md` rules require.
  The docs here link to them and don't replace them.
- `RL_PLAN.md` and `RL_PLAN_Optimized.md` were replaced by [rl.md](rl.md) and [tool-agent.md](tool-agent.md)
  on Dec 13. The originals are in git at commit `c3c9092`. The Nov 30 plan in [`next_steps.md`](../next_steps.md)
  is covered in [rejection-sampling.md](rejection-sampling.md) and [base-models.md](base-models.md).
- `agents/research.md` (literature notes) and `agents/release.md` (packaging) are unchanged.

## Model and adapter names

| Name | What it is |
|---|---|
| 1.5B | `Qwen/Qwen2.5-1.5B-Instruct`, bf16 |
| 7B-4bit | `mlx-community/Qwen2.5-7B-Instruct-4bit`. Fine-tuning it with LoRA is QLoRA |
| `adapters/sft_all`, `sft_high` | 1.5B SFT on sheet answers ([sft.md](sft.md)) |
| `adapters/sft_rft`, `sft_rft_valbest`, `sft_rft_list` | 1.5B RFT, single-answer and list format ([rejection-sampling.md](rejection-sampling.md)) |
| `adapters/q7b4_rft_list`, `q7b4_rft_list_it100` | 7B list RFT; `it100` is the best model ([rejection-sampling.md](rejection-sampling.md)) |
| `adapters/m0_clean_pilot_01` | 7B clean control, trained without dev prompts ([rejection-sampling.md](rejection-sampling.md)) |
| `adapters/grpo_list`, `dr_grpo_list_v1` | 1.5B GRPO and Dr. GRPO ([rl.md](rl.md)) |
| `adapters/smoke_dpo_q7b_test` | 7B DPO smoke test ([preference-tuning.md](preference-tuning.md)) |
| `adapters/q15_sft_high_dev657` | Started Dec 13, holds only a config, no weights ([sft.md](sft.md)) |
