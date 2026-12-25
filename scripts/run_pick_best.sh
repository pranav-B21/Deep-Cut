#!/usr/bin/env bash
# Piece 1 of agents/plans/pick-best-answer.md: list sizes 3-16 and think-then-pick on dev. Resumable; one GPU job at a time.
# Run from any checkout or worktree on the Mac: bash scripts/run_pick_best.sh
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
cd "$W"; source scripts/gpu_guard.sh; export PYTHONPATH=$W
RFT=$MAIN/adapters/rft_dc_first_it100
DISTILL=$(find -L "$MAIN/adapters" "$MAIN/.worktrees/distill-opus/adapters" -maxdepth 1 -name distill_a_it100 2>/dev/null | head -1 || true)
[ -n "$DISTILL" ] || { echo "distill_a_it100 not found under $MAIN"; exit 1; }
for d in "$RFT" "$DISTILL"; do [ -f "$d/adapters.safetensors" ] || { echo "missing adapter: $d"; exit 1; }; done
if [ ! -e data/raw ]; then ln -s "$MAIN/data/raw" data/raw; fi

# The untouched 7B goes last, so stopping early loses its rows first.
MODELS=(--model "rft_dc_first=$RFT" --model "distill_a=$DISTILL" --model "base_7b=")
guard; log "4 prompts first (fails if any takes over 20 s)"
caffeinate -i "$PY" scripts/pick_best.py --limit 4 "${MODELS[@]}"
guard; log "all 84 dev prompts"
caffeinate -i "$PY" scripts/pick_best.py "${MODELS[@]}"
log "done: results/pick_best/REPORT.md"
