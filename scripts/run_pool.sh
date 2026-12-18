#!/usr/bin/env bash
set -euo pipefail
W=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/wave2-pool
cd "$W"; source "$W/../rft-clean657/scripts/gpu_guard.sh"; export PYTHONPATH=$W
guard; log "pool start"
$PY scripts/sample_pool.py --adapter adapters/rft_clean657_it100 --output data/sft/pools/rft_clean657_it100_train657.jsonl \
  --samples 16 --temp 1.0 > results/pool_rft_clean657_it100.log 2>&1
log "pool done"
