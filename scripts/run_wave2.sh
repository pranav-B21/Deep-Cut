#!/usr/bin/env bash
# Wave 2: E (rft_dc_first) then F (dpo_valid_gem_v1), after the shared pool. One GPU job at a time; resumable.
set -euo pipefail
MAIN=/Users/pranavbelligundu/Documents/GitHub/krillion-bot
E=$MAIN/.worktrees/rft-dc-first; F=$MAIN/.worktrees/dpo-valid-gem
source "$MAIN/.worktrees/rft-clean657/scripts/gpu_guard.sh"
POOL=data/sft/pools/rft_clean657_it100_train657.jsonl
CTRL=rft_clean657_it100_dev84
while pgrep -f run_pool.sh > /dev/null; do sleep 60; done
[ "$(wc -l < $MAIN/$POOL)" -ge 650 ] || { log "pool incomplete"; exit 1; }

dev_eval() {  # worktree name adapter
  [ -f "$1/results/$2.summary.json" ] && { log "skip $2"; return; }
  guard; log "eval $2"
  (cd "$1" && PYTHONPATH=$1 $PY scripts/dev_control.py --name "$2" --adapter "$3" --style list --temp 0.7 \
     --samples 32 --against $CTRL > "results/$2.log" 2>&1); log "done $2"
}
rank() {  # worktree name adapter extra...
  local w=$1 n=$2 a=$3; shift 3
  [ -f "$w/results/$n.summary.json" ] && { log "skip $n"; return; }
  guard; log "rank $n"
  (cd "$w" && PYTHONPATH=$w $PY scripts/gem_rank_lm.py --name "$n" --adapter "$a" --split dev --style list \
     --cap 512 --seed 0 --save-scores "$@" > "results/$n.log" 2>&1); log "done $n"
}

# ---- E ----
cd "$E"; export PYTHONPATH=$E
[ -d data/sft/rft_dc_first ] || $PY scripts/prepare_rft_dc_first.py --pool $POOL --output data/sft/rft_dc_first \
  --seed 0 --monitor 24 --max-lists-per-prompt 2 --early-months-max 1 > results/rft_dc_first_data.log 2>&1
if [ ! -f adapters/rft_dc_first/adapters.safetensors ]; then
  guard; log "train E"
  $MAIN/.venv/bin/mlx_lm.lora -c configs/lora_7b4_rft_clean657.yaml --data data/sft/rft_dc_first \
    --adapter-path adapters/rft_dc_first > results/rft_dc_first_train.log 2>&1; log "done train E"
fi
for it in 100 200; do
  ck=adapters/rft_dc_first_it$it
  [ -f $ck/adapters.safetensors ] || { mkdir -p $ck; cp adapters/rft_dc_first/adapter_config.json $ck/
    cp adapters/rft_dc_first/$(printf '%07d' $it)_adapters.safetensors $ck/adapters.safetensors; }
  dev_eval "$E" rft_dc_first_it${it}_dev84 $ck
done

# ---- F ----
cd "$F"; export PYTHONPATH=$F
if [ ! -f data/sft/dpo_valid_gem.jsonl ]; then
  $PY scripts/prepare_dpo_valid_gem.py --output data/sft/dpo_valid_gem_all.jsonl > results/dpo_valid_gem_data.log 2>&1
  # Drop gem-taste pairs from Jul-Aug prompts, where "Deep Cut" covers 40-60% of small sheets.
  $PY - <<'PY' >> results/dpo_valid_gem_data.log
import json, collections
rows=[json.loads(l) for l in open("data/sft/dpo_valid_gem_all.jsonl")]
keep=[r for r in rows if not (r["pair_type"].startswith("G") or r["pair_type"].lower().startswith("gem")) or r["key"][5:7] not in ("07","08")]
open("data/sft/dpo_valid_gem.jsonl","w").write("".join(json.dumps(r)+"\n" for r in keep))
print("kept", len(keep), "of", len(rows), collections.Counter(r["pair_type"] for r in keep))
PY
fi
if [ ! -f adapters/dpo_valid_gem_v1/adapters.safetensors ]; then
  guard; log "train F"
  $PY scripts/dpo_train.py --model mlx-community/Qwen2.5-7B-Instruct-4bit --init-adapter adapters/rft_clean657_it100 \
    --data data/sft/dpo_valid_gem.jsonl --output adapters/dpo_valid_gem_v1 --algo dpo --beta 0.1 --sft-weight 0.22 \
    --learning-rate 1e-5 --steps 120 --save-every 40 --batch-size 4 --grad-accum 4 --seed 0 \
    > results/dpo_valid_gem_v1_train.log 2>&1; log "done train F"
fi
dev_eval "$F" dpo_valid_gem_v1_s80_dev84 adapters/dpo_valid_gem_v1/step_80
dev_eval "$F" dpo_valid_gem_v1_dev84 adapters/dpo_valid_gem_v1
rank "$F" ctrl_list_lm84 adapters/rft_clean657_it100
rank "$F" ctrl_list_lm84_shuf adapters/rft_clean657_it100 --shuffle-prompts --against ctrl_list_lm84
rank "$F" dpo_valid_gem_v1_lm84 adapters/dpo_valid_gem_v1 --against ctrl_list_lm84
rank "$F" dpo_valid_gem_v1_lm84_shuf adapters/dpo_valid_gem_v1 --shuffle-prompts --against dpo_valid_gem_v1_lm84
cd "$F"
$PY scripts/gem_rank_lm.py --compare dpo_valid_gem_v1_lm84 ctrl_list_lm84 --name f_vs_ctrl_lm84 > results/f_compare.log 2>&1
$PY scripts/gem_rank_lm.py --compare dpo_valid_gem_v1_lm84 dpo_valid_gem_v1_lm84_shuf ctrl_list_lm84 ctrl_list_lm84_shuf \
  --name f_prompt_gain_did_lm84 >> results/f_compare.log 2>&1
log "wave 2 finished"
