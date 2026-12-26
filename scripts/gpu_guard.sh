# Sourced by experiment pipelines. Waits until no other MLX job is using the GPU and the Codex runner is paused.
# Works on the Mac and on Vista: MLX itself uses the Apple or the NVIDIA GPU, whichever is there.
MAIN=$(cd "$(dirname "${BASH_SOURCE[0]}")" && cd "$(git rev-parse --git-common-dir)/.." && pwd)   # the main checkout, from any worktree
PY=$MAIN/.venv/bin/python
command -v caffeinate >/dev/null || caffeinate() { shift; "$@"; }  # called as "caffeinate -i COMMAND"; only a Mac needs it
GPU_PATTERN='mlx_lm\.|scripts/evaluate\.py|dev_control\.py|grpo_train\.py|dpo_train\.py|gem_rank\.py|prepare_rft\.py|eval_agent\.py|scripts/daily\.py|pick_best\.py|sample_pool\.py'

log() { echo "[$(date '+%F %T')] $*"; }

guard() {
  local waited=0 others
  while true; do
    others=$(pgrep -fl "$GPU_PATTERN" || true)
    # On Vista another project's job can share the node, so ask the GPU itself.
    if command -v nvidia-smi >/dev/null; then others+=$(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader); fi
    # The Codex runner is a Mac launchd job, so there is nothing to wait for elsewhere.
    if [ -z "$others" ] && { [ "$(uname -s)" != Darwin ] || $PY $MAIN/scripts/iterate.py status 2>/dev/null | grep -q "Paused"; }; then
      if [ $waited = 1 ]; then log "GPU free, continuing"; fi
      return 0
    fi
    if [ $waited = 0 ]; then
      log "waiting: another GPU job is running or the Codex runner is not paused"; echo "$others"; waited=1
    fi
    sleep 60
  done
}
