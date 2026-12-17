#!/usr/bin/env bash
# sft-high-scale pipeline (agents/ideas/sft-high-scale.md). Sequential, one GPU job at a time.
# Resumable: each step is skipped when its output already exists.
set -euo pipefail
W=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/sft-high-scale
cd "$W"
source "$W/scripts/gpu_guard.sh"
LORA=$MAIN/.venv/bin/mlx_lm.lora
AD=$MAIN/adapters
Q15=Qwen/Qwen2.5-1.5B-Instruct
Q7=mlx-community/Qwen2.5-7B-Instruct-4bit
export PYTHONPATH=$W
mkdir -p results
trap 'log "pipeline received a termination signal; stopping"; exit 143' TERM INT HUP

train() {  # tag config
  local out=$AD/$1
  if [ -f "$out/adapters.safetensors" ]; then log "skip train $1"; return; fi
  if [ -d "$out" ]; then mv "$out" "$out.partial.$(date +%s)"; fi
  guard; log "train $1"
  $LORA -c "$W/$2" --data "$W/data/sft/sft_high_dev657" --adapter-path "$out" > "$W/results/$1_train.log" 2>&1
  mkdir -p "${out}_it200"
  cp "$out/adapter_config.json" "${out}_it200/"
  cp "$out/0000200_adapters.safetensors" "${out}_it200/adapters.safetensors"
  log "done train $1"
}

evaluate() {  # name model [adapter]
  if [ -f "$W/results/$1.summary.json" ]; then log "skip eval $1"; return; fi
  rm -f "$W/results/$1.jsonl"  # partial output from an interrupted eval (no summary yet)
  guard; log "eval $1"
  $PY "$W/scripts/evaluate.py" --name "$1" --model "$2" ${3:+--adapter "$3"} --split dev --style plain \
    --samples 16 --temp 1.0 --match-mode semi_strict > "$W/results/$1.log" 2>&1
  $PY "$W/scripts/audit_sample.py" "$1" -n 30 > /dev/null
  log "done eval $1 (valid $($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["valid_rate"])' "$W/results/$1.summary.json"))"
}

train q15_sft_high_dev657 configs/lora_q15_sft_high_dev657.yaml
evaluate scale_q15_base_dev "$Q15"
evaluate scale_q15_sft_high_dev "$Q15" "$AD/q15_sft_high_dev657"
evaluate scale_q15_sft_high_it200_dev "$Q15" "$AD/q15_sft_high_dev657_it200"
evaluate scale_q7b4_base_dev "$Q7"
train q7b4_sft_high_dev657 configs/lora_q7b4_sft_high_dev657.yaml
evaluate scale_q7b4_sft_high_dev "$Q7" "$AD/q7b4_sft_high_dev657"
evaluate scale_q7b4_sft_high_it200_dev "$Q7" "$AD/q7b4_sft_high_dev657_it200"
log "sft-high-scale pipeline complete"
