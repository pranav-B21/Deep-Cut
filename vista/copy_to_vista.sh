#!/bin/bash
# Run on the Mac, once: copy the whole project (every branch folder, uncommitted work, data, adapters) to $WORK on Vista.
#   bash .worktrees/vista/vista/copy_to_vista.sh TACC_USERNAME
# You sign in once. It lists what it would send and asks before sending. If it stops, run it again: finished files are skipped.
# Left out (leave_out.txt): .env files, keys, .venv, caches, and local_llama3_8b_q40 (5.4 GB, a converted public model).
# It only reads on the Mac. It refuses to run once setup.sh has started on Vista, so it can never undo work there.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: bash copy_to_vista.sh TACC_USERNAME"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd -P)
root=${here%%/.worktrees/*}; root=${root%/vista}
[ -d "$root/.git" ] || { echo "$root is not the main project folder"; exit 1; }
name=$(basename "$root")
host="$1@vista.tacc.utexas.edu"
sock="$HOME/.ssh/vista-krill.sock"        # one sign-in shared by the steps below
mkdir -p "$HOME/.ssh"

if pgrep -f "rsync.*vista-krill[.]sock" >/dev/null; then
  echo "A copy is already running in another terminal window. Let it finish."; exit 1
fi
if pgrep -f 'mlx_lm\.|sample_pool\.py|dev_control\.py|pick_best\.py' >/dev/null; then
  echo "A model job is still writing files in this project. Run this when it has finished."; exit 1
fi
ssh -S "$sock" -O exit "$host" 2>/dev/null || true      # a sign-in left over from a stopped copy
echo "Sign in to TACC (password, then token code):"
ssh -M -S "$sock" -o ServerAliveInterval=30 -fN "$host"
trap 'ssh -S "$sock" -O exit "$host" 2>/dev/null || true' EXIT

work=$(ssh -S "$sock" "$host" "bash -lc 'echo WORKDIR=\$WORK'" | sed -n 's/^WORKDIR=//p' | tail -1)
[ -n "$work" ] || { echo "Vista did not say where \$WORK is"; exit 1; }
dest="$work/$name"
if ssh -S "$sock" "$host" "test -e '$dest/.vista/started'"; then
  echo "STOPPED: $dest is already set up. This script is for the first move only; use GitHub from now on."; exit 1
fi

echo "== dry run to $dest"
send() { rsync -a "$@" -e "ssh -S $sock" --exclude-from="$here/leave_out.txt" "$root/" "$host:$dest/"; }
ssh -S "$sock" "$host" "mkdir -p '$dest' && chmod 700 '$dest'"
list=$(mktemp)
inside='^[^ ]*/[^/]*[^/]$'                 # a file or link in a folder, not a folder or one of rsync's own lines
send -n -v > "$list" 2>/dev/null
total=$(sed -n 's/^total size is \([0-9]*\).*/\1/p' "$list")
echo "$(grep -c "$inside" "$list" || true) files and links still to send. The whole project is $((total / 1000000)) MB. Full list: $list"
read -r -p "Send them now? [y/N] " yes
[ "$yes" = y ] || { echo "Nothing was sent."; exit 0; }

send --partial --progress
left=$(send -n -v 2>/dev/null | grep -c "$inside" || true)
[ "$left" = 0 ] || { echo "NOT COMPLETE: $left files still differ. Run this again."; exit 1; }
echo
echo "COPY OK. It is in $dest"
