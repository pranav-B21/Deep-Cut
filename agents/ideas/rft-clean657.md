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

**Evidence** Pending.
