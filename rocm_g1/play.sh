#!/usr/bin/env bash
# Replay the newest checkpoint of a task.  ./play.sh [task] [extra flags...]
#   ./play.sh move_forward                  -> Genesis viewer window
#   ./play.sh move_forward --rec            -> record an mp4
#   ./play.sh move_forward --live_rewards   -> live rewards in the browser at http://localhost:8080
#   CKPT=/path/model_100.pt ./play.sh move_forward
set -e
source "$(dirname "$0")/activate.sh"
cd "$EDEN_ROOT"
task="${1:-move_forward}"; shift || true
ckpt="${CKPT:-$(find "logs/$task" -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)}"
[ -n "$ckpt" ] || { echo "No checkpoint for '$task'; run ./train.sh $task first" >&2; exit 1; }
echo "Checkpoint: $ckpt"
view=(--vis)   # open the viewer unless another output mode was requested
for a in "$@"; do case "$a" in --rec|--vis|--show_viewer|--live[_-]rewards*) view=();; esac; done
exec eden inference --task "$task" --checkpoint "$ckpt" "${view[@]}" "$@"
