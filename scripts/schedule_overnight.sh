#!/usr/bin/env bash
# Start the sft-high-scale pipeline at a given local time (default 23:00), keeping the Mac awake while it runs.
# Usage: scripts/schedule_overnight.sh [HH:MM]. Cancel with: pkill -f schedule_overnight.sh
W=/Users/pranavbelligundu/Documents/GitHub/krillion-bot/.worktrees/sft-high-scale
at=${1:-23:00}
target=$(date -j -f "%H:%M" "$at" +%s)
now=$(date +%s); [ "$target" -le "$now" ] && target=$((target + 86400))
echo "[$(date '+%F %T')] scheduled: pipeline starts at $(date -r $target '+%F %T')"
sleep $((target - now))
echo "[$(date '+%F %T')] starting scheduled run"
exec caffeinate -i bash "$W/scripts/run_sft_high_scale.sh"
