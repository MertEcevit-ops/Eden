#!/usr/bin/env bash
# Train any Eden task.  ./train.sh [task] [extra eden flags...]
#   ./train.sh move_forward
#   ./train.sh velocity_tracking_flat --num_envs 2048
set -e
source "$(dirname "$0")/activate.sh"
cd "$EDEN_ROOT"
task="${1:-move_forward}"; shift || true
# CUDA-graph capture crashes on ROCm (hipErrorStreamCaptureImplicit), so it is always disabled.
exec eden train --task "$task" --override 'env_options: {cuda_graph_options: null}' "$@"
