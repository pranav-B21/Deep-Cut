# Clean 7B list-RFT control (`rft_clean657`)

**Why** Every 7B adapter trained on all of train is contaminated on dev (36 of 84 dev prompts were in the champion's
training data), and the clean pilot `m0_clean_pilot_01` had only 16 updates on 8 layers and changed nothing. Every
Wave 2 candidate (Deep-Cut-first RFT, own-valid vs own-invented DPO, wiki-augmented data) needs a full-size clean
control. Plan: `agents/next_steps.md`, Wave 1.

**Hypothesis** The champion's recipe (`q7b4_rft_list_it100`: 16 layers, rank 16, batch 8, lr 5e-5, ~2 epochs),
trained only on dev-train prompts, raises first-answer validity and Deep Cut+ over the untouched 7B on dev, as it
did on val (44.8 vs 33.1 game pts).

**Expected effect** Against `k61_base84` (valid@1 38.3%, Deep Cut+@1 5.8%, list, temp 0.7, 32 samples): valid@1
+5 to +15 points, Deep Cut+@1 to roughly 8-12%. gem@1 stays ~0.

**Method**
- Data: `scripts/prepare_rft_clean.py` filters the champion's lists (`data/sft/q7b4_rft_obscure_list`, base-7B
  samples with the obscure prompt, accepted answers ordered by sheet score) to the 657 dev-train prompts via
  `scripts/audit_training.py`: 339 lists (32 with a gem first). 24 seeded lists held out for loss monitoring, 315
  train. No dev, val or test prompt is used in training or monitoring.
- Training: `configs/lora_7b4_rft_clean657.yaml` (the champion's config; 200 iters, checkpoints every 50).
- Eval: `scripts/dev_control.py`, list style, temp 0.7, top-p 0.95, 32 samples, `semi_strict`, paired against
  `k61_base84`; checkpoints 100 (the champion's) and 200. Run names `rft_clean657_it100_dev84`, `_it200_dev84`.
- Pipeline: `scripts/run_rft_clean657.sh` (waits for the GPU via `gpu_guard.sh`).

**Decision rule** Keep the checkpoint with the higher Deep Cut+@1 as the control if its valid@1 is within 2 points
of base or better. If neither beats base on Deep Cut+@1 or valid@1 (paired CI excluding 0), report the recipe as not
transferring to clean prompts and use the untouched 7B as the Wave 2 control. Checkpoint choice on dev is a known
optimistic bias; Wave 2 compares against the same checkpoint on the same prompts.

**Cost** Training ~20-40 min, two evals ~15 min each.

**Evidence** (Dec 17, 11:56-12:35) Training took 16 min: monitor loss 4.64 → 0.84 (step 50), 0.89 (100), 0.94
(150), 1.07 (200) while train loss fell to 0.10, so it overfits after ~50-100 steps, like the champion.

| Dev, 84 prompts, list, temp 0.7, 32 samples | valid@1 | Deep Cut+@1 | gem@1 | gem_recall@32 |
|---|---|---|---|---|
| `k61_base84` (untouched 7B) | 38.3% [30.4, 46.2] | 5.8% [3.1, 9.1] | 0 | 0 |
| `rft_clean657_it100_dev84` | 46.4% [39.3, 53.5] | 10.2% [6.3, 14.9] | 0.04% | 1/84 |
| paired vs base | **+8.1 [0.7, 15.6]** | **+4.3 [0.6, 8.5]** | | |
| `rft_clean657_it200_dev84` | 36.4% [29.4, 43.9] | 9.3% [5.5, 14.0] | 0 | 0 |
| paired vs base | −1.9 [−9.2, 5.5] | +3.4 [−0.7, 7.8] | | |

**Decision** Keep `adapters/rft_clean657_it100` as the Wave 2 control. The champion's recipe transfers to clean
prompts: both first-answer gains exclude 0, close to the expected effect. Step 200 overfits and loses the validity
gain. No gem progress (as expected). Checkpoint 100 was picked on dev, so its dev numbers are slightly optimistic;
Wave 2 candidates are compared against it on the same prompts. Invention audit of 40 misses (subagent labels, 8
spot-checked, all agreed): I 4, W 19, F 3, A 14. Invented share of guesses **5.4% [2.1, 12.4]** (k62_hist84 4.0%,
M0 val 6.4%: within noise); broad rule I+W 30.8%. 43% of misses are real answers that fit (aliases such as "Tuvalu
Dollar" vs "Tuvaluan dollar", or sheet gaps), so true validity is well above 46%. Most remaining errors are real
things that miss the prompt's constraint (W), not inventions. `results/rft_clean657_it100_dev84.audit.jsonl`.
