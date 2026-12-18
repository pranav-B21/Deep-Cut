#!/usr/bin/env bash
set -euo pipefail
W=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/rft-rare-dc
cd "$W"; source "$W/scripts/gpu_guard.sh"; export PYTHONPATH=$W
ev() {  # name adapter temp [samples]
  [ -f "results/$1.summary.json" ] && { log "skip $1"; return; }
  guard; log "eval $1"
  $PY scripts/dev_control.py --name "$1" --adapter "$2" --style list --temp "$3" ${4:+--samples $4} \
    --against rft_clean657_it100_dev84 > "results/$1.log" 2>&1; log "done $1"
}
if [ ! -f adapters/rft_rare_dc/adapters.safetensors ]; then
  guard; log "train rft_rare_dc"
  $MAIN/.venv/bin/mlx_lm.lora -c configs/lora_7b4_rft_clean657.yaml --data data/sft/rft_rare_dc \
    --adapter-path adapters/rft_rare_dc > results/rft_rare_dc_train.log 2>&1; log "done train"
fi
for it in 100 200; do
  ck=adapters/rft_rare_dc_it$it
  [ -f $ck/adapters.safetensors ] || { mkdir -p $ck; cp adapters/rft_rare_dc/adapter_config.json $ck/
    cp adapters/rft_rare_dc/$(printf '%07d' $it)_adapters.safetensors $ck/adapters.safetensors; }
  ev rft_rare_dc_it${it}_dev84 $ck 0.7 32
done
ev ctrl_greedy_dev84 adapters/rft_clean657_it100 0
ev ctrl_t10_dev84 adapters/rft_clean657_it100 1.0 32
ev dcfirst_greedy_dev84 adapters/rft_dc_first_it100 0
ev dcfirst_t10_dev84 adapters/rft_dc_first_it100 1.0 32
log "finished"
