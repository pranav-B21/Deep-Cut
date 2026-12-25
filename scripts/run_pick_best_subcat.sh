#!/usr/bin/env bash
# Follow-up in agents/ideas/pick-best-coverage.md: one subcategory per answer, rft_dc_first, dev. Resumable; one GPU job at a time.
set -euo pipefail
W=$(cd "$(dirname "$0")/.." && pwd)
cd "$W"; source scripts/gpu_guard.sh; export PYTHONPATH=$W
if [ ! -e data/raw ]; then ln -s "$MAIN/data/raw" data/raw; fi
RUN=(caffeinate -i "$PY" scripts/pick_best.py --settings subcat8,subcat16 --model "rft_dc_first=$MAIN/adapters/rft_dc_first_it100")
guard; log "4 prompts first"; "${RUN[@]}" --limit 4
guard; log "all 84 dev prompts"; "${RUN[@]}"
log "done: results/pick_best/REPORT.md"
