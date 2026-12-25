#!/bin/bash
# Run on a Vista GPU node: one command inside the project's Linux container, in the folder you are in.
#   bash vista/run.sh python scripts/compare.py        # with no command it opens a shell
# Why a container: MLX's NVIDIA build needs glibc 2.35 and Vista has an older one. Code, data and packages stay outside it.
# The project also appears at its Mac path, so older scripts with that path written in them still work.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
root=${here%%/.worktrees/*}
if [ -n "${APPTAINER_CONTAINER:-}" ]; then exec "${@:-bash}"; fi
if ! command -v apptainer >/dev/null; then
  set +u; type module >/dev/null 2>&1 || . /etc/profile; module load tacc-apptainer; set -u
  command -v apptainer >/dev/null || { echo "no apptainer here: start a GPU node first (idev -p gh-dev -N 1 -n 1 -m 120)"; exit 1; }
fi
scratch=$SCRATCH/$(basename "$root")
binds=$(for p in "$root" "$SCRATCH" "$(cd "$SCRATCH" && pwd -P)"; do echo "/$(echo "$p" | cut -d/ -f2)"; done | sort -u | paste -sd, -)
exec apptainer exec --nv --cleanenv -B "$binds" -B "$root:/Users/pranavbelligundu/Documents/GitHub/krillion-bot" --pwd "$(pwd -P)" \
  --env "PATH=$root/.venv/bin:$root/.vista/bin:/usr/local/bin:/usr/bin:/bin,HF_HOME=$scratch/hf,TERM=${TERM:-xterm}" \
  --env "UV_LIBC=gnu,UV_CACHE_DIR=$scratch/uv-cache,UV_PYTHON_INSTALL_DIR=$root/.vista/python,UV_LINK_MODE=copy,PYTHONNOUSERSITE=1" \
  "$root/.vista/ubuntu.sif" "${@:-bash}"
