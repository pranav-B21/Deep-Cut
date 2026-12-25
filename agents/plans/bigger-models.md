# Fine-tuning a model bigger than 7B

Every fine-tune so far used `Qwen2.5-1.5B-Instruct` or `Qwen2.5-7B-Instruct-4bit`. This plan runs the recipe that
works, rejection-sampling fine-tuning on the model's own valid answers ([rejection-sampling.md](rejection-sampling.md)),
on a larger base. Measuring untouched larger models is a separate step, the `GOAL.md` feasibility gate, and is covered
in [base-models.md](base-models.md). This plan starts only after that gate passes.

Status, Dec 13: not started.

## Why

RFT can only keep gems the model already samples. The 7B list RFT (`q7b4_rft_list_it100`) is the best model on every
val metric, and it produced 0 gems on the 48 dev prompts it never trained on. The untouched 7B with the gem prompt
produced 3 gems in 2,688 draws, all on one prompt (`q7b_base_gem_dev84`, gem_recall@32 1.2%). On the prompts where a
model never samples the gem, reordering its answers can't produce a gem. So for an RFT-style recipe, the base
model's gem_recall@32 (or recall at a larger sample count) is roughly the ceiling on gem@1. At 1.2%, the 7B's ceiling
is far below the 5% `GOAL.md` target.

## Depends on

- **`GOAL.md` agenda item 2, the feasibility gate.** It passes if an untouched candidate reaches gem_recall@32 ≥ 5% or
  gem-rank recall@10 ≥ 15% on dev, with the paired CI against the 7B excluding 0. If no candidate passes, this plan
  doesn't run and the target goes back to the human.
- As of Dec 13 13:15, the full Qwen3-14B gem-rank run (`q14b_base_gem_rank84`) is running. Its 4-prompt smoke
  (`smoke_q14b_gem_rank4`) is too small to read: median gem percentile 54.6% vs 57.8% for the 7B on the same 4
  prompts, recall@100 0.25 vs 0. The 14B needed 192 s for those 4 prompts against 23 s for the 7B (while sharing the
  GPU with a training job), so the 84-prompt rank run may take one to two hours. The matching sampled run
  (gem_recall@32) hasn't started.
- [sft.md](sft.md), `sft-high-scale`: its decision rule says 14B is next if the 7B invents at most half as much as
  the 1.5B after the same `sft_high` fine-tune. Results are due the evening of Dec 13. That experiment is about plain
  SFT, but a "yes" there is more evidence that knowledge limits invention.

## Candidates

Both are in the local Hugging Face cache. Anything else needs the human to download it.

| Model | Type | Layers | Weights on disk | Status |
|---|---|---|---|---|
| `mlx-community/Qwen3-14B-4bit` | dense | 40 | 7.8 GB | Downloaded; gem-rank run in progress |
| `mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit` | MoE, 128 experts, 8 active per token | 48 | 17.2 GB | Still downloading at 13:15 |
| `mlx-community/Qwen2.5-7B-Instruct-4bit` (reference) | dense | 28 | 4.0 GB | Current base |

The installed `mlx_lm` (0.32.2) can put LoRA layers on quantized MoE expert layers (`LoRASwitchLinear`), so both
candidates can be fine-tuned with `mlx_lm.lora`. That support hasn't been tried here yet.

## Hypothesis, expected effect, cost

- **Hypothesis.** A base that samples the gem on more prompts gives RFT more gems to keep, so the same gem-weighted
  RFT recipe reaches a higher gem@1 on it than on the 7B.
- **Expected effect.** If the gate passes at its 5% recall bar, gem@1 after RFT should land between the base's gem@1
  and its gem_recall@32, so 0-5%. My guess is under 2%, which is progress toward M2 and not the Done target.
  valid@1 and Deep Cut+@1 should match or beat the 7B control, since RFT raised both on the 7B.
- **Cost.** Sampling the RFT data is the biggest job. The Dec 4 7B run sampled 32 answers for 755 prompts in about 85
  minutes. The 14B has twice the 7B's parameters, so budget 3-6 hours for 657 prompts and time 8 prompts first.
  QLoRA training at 100-150 updates should take 1-2 hours. On the 7B, one dev evaluation (sampled run plus gem rank)
  took about 25 minutes; expect 1-2 hours per checkpoint for the 14B. Total: about a day of GPU time, which can't
  overlap other GPU jobs on this machine. These are estimates; replace them with the smoke timings.

## Method

Step 0 is the gate. Steps 1-7 run only if it passes, on the candidate that passed with the higher gem_recall@32.

1. **Smoke checks (4 prompts each).**
   - Latency: `scripts/dev_control.py --model <base> --style gem --temp 0.7 --limit 4`. Every answer must come back
     well under 20 s; the 7B takes about 1 s.
   - Template: for one training row, check that the tokens `mlx_lm.lora` trains on equal the tokens
     `dev_control.py` builds at inference (system prompt, user prompt, generation prompt, answer). Qwen3's chat
     template adds an empty think block when thinking is off; train and eval have to agree on it.
   - Memory: 10 training iterations; read peak memory from the `mlx_lm.lora` log. Stop if it exceeds about 36 GB
     (three quarters of the machine's 48 GB).
2. **Sample RFT data on the 657 dev-train prompts.** `scripts/prepare_rft.py --model <base>` with the gem prompt
   (add `gem` to its `--style` choices, a one-line change), 32 samples per prompt, temp 0.7. Keep answers on the sheet
   under `semi_strict`. A sample missing from the sheet is dropped and never used as a negative.
   Training must not touch the 84 dev prompts; check the file with `scripts/audit_training.py`.
3. **Build training lists, gem first.** `scripts/prepare_list_rft.py`, ordered gem, Deep Cut, Rare, so the first
   line is the pick. That matches the champion's list format, so the comparison with the 7B changes one thing, the
   base. Keep every prompt where the model sampled a gem; that set is the point of the experiment, so count it and
   report it.
4. **Train the matched 7B control.** Run steps 2-3 on the 7B with identical settings. The only clean 7B adapter on
   dev-train today is `m0_clean_pilot_01` (339 examples, 16 updates), which is too small to compare against.
5. **Train and pick checkpoints.** QLoRA, rank 16, 16 layers, lr 5e-5, batch 4 with 2-step accumulation if memory
   requires it. The 7B list RFT overfit after 100 iterations, so save every 25 and pick on dev gem rank and valid@1,
   not val loss.
6. **Evaluate on dev, paired against the 7B control.** `dev_control.py --style list --temp 0.7 --samples 32
   --against <7B control run>`, `gem_rank.py --against <7B control rank run>`, and a 40-miss invention audit.
   Append every run to `results/LEDGER.jsonl`.
7. **Promotion.** If it wins on dev, retrain on all 755 train prompts and run the val promotion check from
   `GOAL.md`.

## Decision rules (set before running)

| Outcome on dev | Next |
|---|---|
| Bigger RFT beats the 7B RFT control on gem@1 or gem_recall@32, paired CI excluding 0, guardrails within 2 points | Promote through val. Use this base for [reasoning-traces.md](reasoning-traces.md) and DPO |
| Gem rank improves (paired CI excludes 0) but gem@1 doesn't | Counts under the `GOAL.md` promotion rule while both are near 0. Try DPO on top ([preference-tuning.md](preference-tuning.md)) |
| No difference on any gem metric | Report as within noise. A size step up the same family is unlikely to help; tell the human |
| Invention rises above the 7B control's | Stop and audit before anything else |

After 3 failed attempts in this direction, write a post-mortem and move on (`GOAL.md` operating rule 4).

## What to watch

- **Qwen2.5 to Qwen3 is a family change as well as a size change.** A gain could come from Qwen3's newer training
  data rather than its size. A Qwen3-8B row would separate the two; it isn't in the cache, so ask the human before
  downloading it.
- Both candidates are 4-bit like the 7B, so this comparison avoids the bf16-vs-4-bit confound in
  [sft.md](sft.md)'s `sft-high-scale`.
- Qwen3-14B has a thinking mode. Keep it off for every run in this plan; a thinking run belongs to
  [reasoning-traces.md](reasoning-traces.md) and needs its own latency check.
- Dev sheets are small (median 925 answers). In the Codex audit of 40 dev misses from the 7B RFT, 21 were real
  answers missing from the sheet, so read invention from the audit, not the miss rate.
- Free disk was 128 GB on Dec 13. `GOAL.md` says to stop launching runs below 40 GB; a 30B adapter is small, but
  merged weights would be about 17 GB.
