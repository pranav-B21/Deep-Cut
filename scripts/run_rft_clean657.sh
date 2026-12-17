#!/usr/bin/env bash
# Clean 7B list-RFT control (agents/ideas/rft-clean657.md). One GPU job at a time; resumable.
set -euo pipefail
W=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/rft-clean657
cd "$W"
source "$W/scripts/gpu_guard.sh"
AD=$MAIN/adapters/rft_clean657
export PYTHONPATH=$W
trap 'log "received a termination signal; stopping"; exit 143' TERM INT HUP

if [ ! -f "$AD/adapters.safetensors" ]; then
  guard; log "train rft_clean657"
  $MAIN/.venv/bin/mlx_lm.lora -c configs/lora_7b4_rft_clean657.yaml --data data/sft/rft_clean657 \
    --adapter-path "$AD" > results/rft_clean657_train.log 2>&1
  log "done train"
fi
for it in 100 200; do
  ck=$MAIN/adapters/rft_clean657_it$it
  if [ ! -f "$ck/adapters.safetensors" ]; then
    mkdir -p "$ck"; cp "$AD/adapter_config.json" "$ck/"
    cp "$AD/$(printf '%07d' $it)_adapters.safetensors" "$ck/adapters.safetensors"
  fi
  name=rft_clean657_it${it}_dev84
  if [ -f "results/$name.summary.json" ]; then log "skip $name"; continue; fi
  guard; log "eval $name"
  $PY scripts/dev_control.py --name "$name" --adapter "$ck" --style list --temp 0.7 --samples 32 \
    --against k61_base84 > "results/$name.log" 2>&1
  log "done $name"
done
log "pipeline finished"
