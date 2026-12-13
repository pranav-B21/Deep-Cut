# From a checkpoint to a local model

The finish line is a reproducible local MLX package that passes [M3](../GOAL.md).
The runner checks recorded evidence and the package before it accepts DONE.
Public distribution needs separate human review under the project rules
and the [data notice](https://raw.githubusercontent.com/Microhx/krillion-answers/main/DATA-NOTICE.md).
No uploads or pushes.

## Selection

Use `.venv/bin/python -m scripts.prepare_dev` to reproduce the fixed partition.
Use `.venv/bin/python -m scripts.audit_training data/sft/q7b4_rft_obscure_list/train.jsonl --export`
once in a fresh worktree to filter historical lists. Train from the untouched
base for dev comparisons. Never select recipes from the old adapter's dev score.

Start with four prompts via `.venv/bin/python -m scripts.dev_control --name smoke --limit 4`.
Omit the limit for 84 prompts. Compare a new run using `--adapter adapters/NAME
--against CONTROL_RUN` at the same settings. Temperature zero produces one
submission per prompt. A positive temperature produces 32 independent
samples per prompt and reports recall separately. A sampled hit is never
substituted for a missed first answer. Keep developing the same idea while
the evidence supports it. See [research notes](research.md).

## Release evidence

Keep these records alongside the chosen worktree. Include previous test
runs from other worktrees when checking the seven-day lock. Never use a
test result for candidate selection.

- `results/CHAMPION.json` records the winning recipe, commit, metrics,
  validation run and paired promotion evidence. Set `promoted_on_val` true
  only after review. Include `base_model`, exact 40-character `revision`,
  relative `adapter_path`, `decoding` (style, temp, top_p, max_tokens),
  `m0_test` and `test` run IDs.
- Keep `results/LEDGER.jsonl` and `results/TEST_LEDGER.md`. Record every
  test ID, date and reason. The checker compares M0 and final timestamps.
  Review the entire ledger for intervening runs before launching a test.
- Both `results/<run>.summary.json` files require name, date (ISO with
  timezone), split, prompts, samples, temp, match_mode, audit_misses,
  adapter_sha256, and [estimate, low, high] arrays for gem@1, valid@1,
  deepcut+@1 and invented@1. Use paired prompt bootstraps for promotion.
  Include the final run's base_model, revision, decoding, max_seconds,
  adapter_config_sha256 and prompts_sha256. Hash the evaluated adapter
  weights, adapter_config.json and krillion/prompts.py. Archive audit
  labels and timing evidence for human review.

## Package and verify

Run in the winning worktree, substituting the final test run ID.

```bash
.venv/bin/python scripts/model_release.py build
.venv/bin/python releases/RUN_ID/play.py --smoke
.venv/bin/python scripts/model_release.py verify
```

The package contains the adapter, decoding settings, first-answer parser,
pinned dependencies, model card, checksums and evaluation summary. It uses
the cached base model at the recorded revision. The four synthetic prompts
test loading, nonempty answers and latency. Review the actual validation
promotion, audit and timing records independently. The checker reads
recorded metrics and does not re-evaluate the locked set.

For an offline packaging rehearsal use `scripts/model_release.py preview`
with the project Python. The resulting `releases/preview` uses the older
7B list adapter and is ineligible for release.
