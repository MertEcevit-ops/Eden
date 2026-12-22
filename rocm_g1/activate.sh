# Usage:  source rocm_g1/activate.sh
# Sets up the Eden + ROCm environment for the current shell only.
ROCM_G1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; export ROCM_G1
export EDEN_ROOT="$(dirname "$ROCM_G1")"
# ROS / CARLA paths exported from ~/.bashrc broke numpy inside the venv; clear them for this shell.
unset PYTHONPATH LD_LIBRARY_PATH
export PYTHONNOUSERSITE=1
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"   # RX 9070 XT; hides the integrated Raphael iGPU
source "${VENV:-$EDEN_ROOT/.venv}/bin/activate"
# The Genesis/Quadrants AMD backend pre-allocates its VRAM pool and the default is too small
# ("Out of AMDGPU pre-allocated memory"). The rest of the 16 GB stays for PyTorch and the desktop.
export QD_DEVICE_MEMORY_GB="${QD_DEVICE_MEMORY_GB:-8}"
