#!/usr/bin/env bash
# Train a model to pick from its own list, against a matched Direct arm (agents/ideas/pick-from-list.md). Dev only.
# On the Mac, from any worktree:  bash scripts/run_pick8.sh smoke   then   bash scripts/run_pick8.sh
# Resumable; one GPU job at a time. "smoke" runs every step at tiny size under its own names, to time it.
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
cd "$W"; source scripts/gpu_guard.sh; export PYTHONPATH=$W
if [ ! -e data/raw ]; then ln -s "$MAIN/data/raw" data/raw; fi
POOL=$MAIN/data/sft/pools/rft_clean657_it100_train657.jsonl
RUN=pick8; FOLD_ITERS=100; SAMPLE=(); BUILD=(); EVAL=(--samples 32 --against rft_dc_first_it100_dev84)
GREEDY=(--against dcfirst_greedy_dev84); TRAIN=()
if [ "${1:-}" = smoke ]; then
  RUN=smoke_pick8; FOLD_ITERS=4; SAMPLE=(--limit 8 --samples 4); BUILD=(--monitor 2)
  EVAL=(--samples 4 --limit 4); GREEDY=(--limit 4); TRAIN=(--batch-size 1 --val-batches 1)
fi
D=data/sft/$RUN; mkdir -p results adapters

step() {  # name, command...: run under the GPU guard, log and time it
  local name=$1 start; shift
  guard; log "$name"; start=$SECONDS
  caffeinate -i "$@" > "results/${RUN}_$name.log" 2>&1 || { log "$name failed"; tail -20 "results/${RUN}_$name.log"; exit 1; }
  log "$name took $((SECONDS - start)) s"
}
train() {  # name, config, data, iterations
  local out=adapters/${RUN}_$1
  if [ -f "$out/done" ]; then log "skip train $1"; return; fi
  step "train_$1" "$MAIN/.venv/bin/mlx_lm.lora" -c "$2" --data "$3" --adapter-path "$out" --iters "$4" ${TRAIN[@]+"${TRAIN[@]}"}
  if grep -q "longer than" "results/${RUN}_train_$1.log"; then log "train $1 cut off long examples; stopping"; exit 1; fi
  touch "$out/done"
}
sample() {  # trained half, other half. sample_pool.py resumes by itself
  if [ -f "$D/pool_$1.done" ]; then log "skip sample $1"; return; fi
  step "sample_$1" "$PY" scripts/sample_pool.py --adapter "adapters/${RUN}_fold_$1" --keys-file "$D/folds/keys_$2.json" \
    --max-guesses 8 --max-tokens 160 --output "$D/pool_$1.jsonl" ${SAMPLE[@]+"${SAMPLE[@]}"}
  touch "$D/pool_$1.done"
}
evaluate() {  # arm, style, max tokens
  local a=adapters/${RUN}_$1
  if [ ! -f "results/${RUN}_$1_dev84.summary.json" ]; then
    step "$1_dev84" "$PY" scripts/dev_control.py --name "${RUN}_$1_dev84" --adapter "$a" --style "$2" --max-tokens "$3" \
      --temp 0.7 --save-raw "${EVAL[@]}"
  fi
  if [ ! -f "results/${RUN}_$1_greedy_dev84.summary.json" ]; then  # one prompt at a time, so the latency is real
    step "$1_greedy_dev84" "$PY" scripts/dev_control.py --name "${RUN}_$1_greedy_dev84" --adapter "$a" --style "$2" \
      --max-tokens "$3" --temp 0 --batch-size 1 --save-raw "${GREEDY[@]}"
  fi
}

[ -f "$D/folds/folds.json" ] || "$PY" scripts/prepare_pick.py folds --pool "$POOL" --output "$D/folds"
train fold_a configs/lora_7b4_rft_clean657.yaml "$D/folds/fold_a" $FOLD_ITERS
train fold_b configs/lora_7b4_rft_clean657.yaml "$D/folds/fold_b" $FOLD_ITERS
sample a b
sample b a
[ -f "$D/arms/stats.json" ] || "$PY" scripts/prepare_pick.py build --folds "$D/folds" --pool-a "$D/pool_a.jsonl" \
  --pool-b "$D/pool_b.jsonl" --output "$D/arms" ${BUILD[@]+"${BUILD[@]}"}
cp "$D/arms/stats.json" "results/${RUN}_data.summary.json"
ITERS=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['iters'])" "$D/arms/stats.json")
if [ "$RUN" = smoke_pick8 ]; then ITERS=4; fi
train direct configs/lora_7b4_pick.yaml "$D/arms/direct" "$ITERS"
train pick configs/lora_7b4_pick.yaml "$D/arms/pick" "$ITERS"
evaluate direct list 80
evaluate pick pick 256
for kind in "" greedy_; do
  [ -f "results/${RUN}_compare_${kind}dev84.summary.json" ] || "$PY" scripts/score_pick.py --pick "${RUN}_pick_${kind}dev84" \
    --direct "${RUN}_direct_${kind}dev84" --name "${RUN}_compare_${kind}dev84"
done
log "done. Next: label the 40 misses in results/${RUN}_{direct,pick}_dev84.misses.jsonl"
