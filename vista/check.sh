#!/bin/bash
# Run on a Vista GPU node, after setup.sh: does the GPU work, and do we get the Mac's numbers?
#   cd $WORK/krillion-bot/.worktrees/vista && bash vista/check.sh
# It trains nothing that is kept and writes only to .vista/.
set -euo pipefail
cd "$(dirname "$0")/.."
here=$(pwd -P); root=${here%%/.worktrees/*}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
bash vista/run.sh env PYTHONPATH="$here" python -u vista/check.py "$root" 2>&1 | tee "$root/.vista/check.log"
