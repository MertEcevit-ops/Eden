#!/usr/bin/env bash
# Training curves at http://localhost:6006
source "$(dirname "$0")/activate.sh"
exec tensorboard --logdir "$EDEN_ROOT/logs" "$@"
