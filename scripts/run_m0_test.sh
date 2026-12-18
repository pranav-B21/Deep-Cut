#!/usr/bin/env bash
# M0 test baseline (GOAL.md): the champion once on test, then its 40-miss invention audit. Run after Dec 19 17:40 PT.
set -euo pipefail
W=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/m0-test
cd "$W"; source "$W/../rft-clean657/scripts/gpu_guard.sh"; export PYTHONPATH=$W
guard; log "M0 test baseline"
$PY scripts/dev_control.py --name m0_champion_test128 --adapter adapters/q7b4_rft_list_it100 --split test \
  --style list --temp 0.7 --samples 32 --test-reason "M0 baseline of the champion (GOAL.md)" > results/m0_champion_test128.log 2>&1
log "done"
