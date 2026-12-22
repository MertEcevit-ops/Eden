#!/usr/bin/env bash
# Drive the trained G1 with the keyboard: W/S forward-back, A/D sideways, Q/E turn.
#   ./play_keyboard.sh                         -> checkpoints/g1_flat_model_11001.pt (bundled)
#   CKPT=latest ./play_keyboard.sh             -> newest checkpoint under logs/velocity_tracking_flat
#   CKPT=/path/model_5000.pt ./play_keyboard.sh
# Keys are read globally (pynput), even when the viewer window is not focused.
set -e
export QD_DEVICE_MEMORY_GB="${QD_DEVICE_MEMORY_GB:-2}"   # one robot; small enough to run next to a training job
source "$(dirname "$0")/activate.sh"
cd "$EDEN_ROOT"
ckpt="${CKPT:-$ROCM_G1/checkpoints/g1_flat_model_11001.pt}"
if [ "$ckpt" = latest ]; then
  ckpt="$(find logs/velocity_tracking_flat -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
fi
[ -f "$ckpt" ] || { echo "Checkpoint not found: $ckpt" >&2; exit 1; }
echo "Checkpoint: $ckpt"
exec python examples/projects/locomotion/velocity_tracking/main.py play --task flat --robot g1 --model "$ckpt" --vel-max 1.0 --ang-max 0.5 "$@"
