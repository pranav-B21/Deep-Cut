#!/usr/bin/env bash
# 7B Dr. GRPO (agents/ideas/grpo-7b.md): same trainer settings as adapters/dr_grpo_list_v1 (1.5B),
# warm start adapters/q7b4_rft_list_it100, val list eval matching the Dec 4 comparison table.
set -euo pipefail
G=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/grpo-7b
cd "$G"
source "$G/scripts/gpu_guard.sh"
AD=$MAIN/adapters
Q7=mlx-community/Qwen2.5-7B-Instruct-4bit
OUT=$AD/q7b4_dr_grpo_list_v1
RUN=q7b4_dr_grpo_list_v1_val
export PYTHONPATH=$G
mkdir -p results

if [ -f "$OUT/adapters.safetensors" ]; then log "skip train"; else
  if [ -d "$OUT" ]; then mv "$OUT" "$OUT.partial.$(date +%s)"; fi
  guard; log "train q7b4_dr_grpo_list_v1"
  $PY "$G/scripts/grpo_train.py" --rft-adapter "$AD/q7b4_rft_list_it100" --output "$OUT" --model "$Q7" \
    --algo dr_grpo --steps 300 --prompts-per-step 8 --updates-per-batch 1 --group-size 8 --temp 1.0 \
    --max-tokens 80 --max-guesses 5 --sheet-cap 0 --match-mode semi_strict --reward-mode convex \
    --invalid-penalty 0.2 --duplicate-penalty 0.15 --krillion-bonus 0.0 --uniqueness-alpha 0.3 \
    --kl-coef 0.02 --clip-low 0.8 --clip-high 1.28 --grad-clip 1.0 --learning-rate 1e-5 \
    --save-every 50 --seed 0 > "$G/results/q7b4_dr_grpo_list_v1_train.log" 2>&1
  log "done train"
fi

if [ -f "$G/results/$RUN.summary.json" ]; then log "skip eval"; else
  guard; log "eval $RUN"
  $PY "$G/scripts/evaluate.py" --name "$RUN" --model "$Q7" --adapter "$OUT" --style list --split val \
    --samples 16 --temp 1.0 > "$G/results/$RUN.log" 2>&1
  $PY - "$G" "$RUN" <<'PYEOF'
import datetime, json, subprocess, sys
root, run = sys.argv[1], sys.argv[2]
s = json.load(open(f"{root}/results/{run}.summary.json"))
keys = ["list_max", "game_points_5_guesses", "hit_deepcut_or_better", "valid_rate",
        "first_guess_deepcut_or_better", "first_guess_krillion", "greedy_valid_rate", "n_invalid"]
line = {"name": run, "kind": "evaluate", "split": s["split"], "base_model": s["model"], "adapter": s["adapter"],
        "style": s["style"], "samples": s["samples"], "temp": s["temp"], "seed": s["seed"],
        "metrics": {k: s.get(k) for k in keys}, "date": datetime.date.today().isoformat(),
        "commit": subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()}
open(f"{root}/results/LEDGER.jsonl", "a").write(json.dumps(line) + "\n")
PYEOF
  log "done eval"
fi
$PY "$G/scripts/compare.py" rft_list_format_val dr_grpo_list_v1_val q7b4_rft_list_it100_val "$RUN" \
  > "$G/results/grpo_7b_compare.txt" 2>&1 || true
log "grpo-7b pipeline complete"
