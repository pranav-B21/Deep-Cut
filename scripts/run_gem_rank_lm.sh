#!/usr/bin/env bash
# Length-banded gem rank + shuffled-prompt control for the 30B pair (agents/ideas/gem-rank-length.md).
set -euo pipefail
G=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/gem-rank-lm
cd "$G"; source scripts/gpu_guard.sh
while pgrep -f run_rft_clean657.sh > /dev/null; do sleep 60; done   # let the RFT pipeline finish first
export PYTHONPATH=$G
M=mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
A=$MAIN/adapters/dpo_q30b_gem_v1
C="--model $M --split dev --style gem --cap 512 --seed 0 --save-scores"
run() { local n=$1; shift; [ -f "results/$n.summary.json" ] && { log "skip $n"; return; }; guard; log "run $n"
  $PY scripts/gem_rank_lm.py --name "$n" "$@" > "results/$n.log" 2>&1; log "done $n"; }
run dpo_q30b_gem_v1_lm84 --adapter $A $C --against dpo_q30b_gem_v1_rank84
run dpo_q30b_gem_v1_lm84_shuf --adapter $A $C --shuffle-prompts --against dpo_q30b_gem_v1_lm84
run q30b_base_lm84 $C --against q30b_base_gem_rank84
run q30b_base_lm84_shuf $C --shuffle-prompts --against q30b_base_lm84
for args in "dpo_q30b_gem_v1_lm84 dpo_q30b_gem_v1_lm84_shuf prompt_gain_dpo_q30b_lm84" \
            "q30b_base_lm84 q30b_base_lm84_shuf prompt_gain_q30b_base_lm84" \
            "dpo_q30b_gem_v1_lm84 q30b_base_lm84 dpo_vs_base_q30b_lm84"; do
  set -- $args; $PY scripts/gem_rank_lm.py --compare $1 $2 --name $3 >> results/gem_rank_lm_compare.log 2>&1
done
$PY scripts/gem_rank_lm.py --compare dpo_q30b_gem_v1_lm84 dpo_q30b_gem_v1_lm84_shuf q30b_base_lm84 q30b_base_lm84_shuf \
  --name prompt_gain_did_q30b_lm84 >> results/gem_rank_lm_compare.log 2>&1
log "pipeline finished"
