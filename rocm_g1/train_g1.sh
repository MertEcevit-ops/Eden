#!/usr/bin/env bash
# G1 humanoid velocity tracking on flat ground (the policy driven by play_keyboard.sh).
# Runs as a systemd --user service so it survives closing the terminal:
#   ./train_g1.sh                                   -> from scratch
#   ITERS=1000 ./train_g1.sh --checkpoint X.pt      -> 1000 more iterations from X (iteration count continues)
#   systemctl --user stop eden-g1                   -> stop
#   tail -f "$EDEN_ROOT/logs/g1_train.log"          -> follow
# Reward knobs (env vars, defaults = the late-stage values): AIR LINSTD POSE ANGW ANGSTD
#
# Changes vs. Eden's defaults (with the defaults the robot first learned to throw itself over,
# then to stand still):
#   init_std 1.0 -> 0.6 | action-rate penalties -0.1/-0.05 -> -0.03/-0.01
#   linear tracking weight 2 -> 3, std 0.5 -> 0.8 (partial credit while still slow) | angular std 0.71 -> 0.5
#   feet_air_time step reward added (80, later 50), foot slip penalty -0.1 -> -1.0 (the robot was dragging its feet)
#   standing-env ratio 0.1 -> 0.2
#   after iteration 4500: step reward 50 -> 20, pose weight 1 -> 2, linear std 0.8 -> 0.6
#   after iteration 10001: in-place turning was weak (esp. to the right) -> angular weight 2 -> 4
#     (a sharper std of 0.25 was tried first and made the robot stop turning at all)
# See README.md for the exact stage-by-stage commands that produced checkpoints/g1_flat_model_11001.pt.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; EDEN_ROOT="$(dirname "$HERE")"
export ITERS="${ITERS:-10001}"
mkdir -p "$EDEN_ROOT/logs"
FEET='[left_ankle_roll_link, right_ankle_roll_link]'
R='_option_module_: eden.options.managers.rewards, _option_class_: RewardTermOptions'
systemctl --user reset-failed eden-g1 2>/dev/null || true
exec systemd-run --user --unit=eden-g1 --working-directory="$HERE" \
  systemd-inhibit --what=idle --why="G1 training" \
  bash -c "exec ./train.sh velocity_tracking_flat --run_name g1_flat \
    --override 'runner_options: {max_iterations: $ITERS, actor: {distribution_cfg: {init_std: 0.6}}}' \
    --override 'reward_options: {action_rate_l2: {weight: -0.03}, action_rate_l2_smooth: {weight: -0.01}, track_linear_velocity: {weight: 3.0, params: {std: ${LINSTD:-0.6}}}, pose: {weight: ${POSE:-2.0}}, track_angular_velocity: {weight: ${ANGW:-2.0}, params: {std: ${ANGSTD:-0.5}}}, foot_slip: {weight: -1.0}, feet_air_time: {$R, name: feet_air_time, weight: ${AIR:-20}, entity_name: robot, command_name: velocity_command, command_threshold: 0.05, target_s: 0.1, feet_link_names: $FEET}}' \
    --override 'command_options: {velocity_command: {rel_standing_envs: 0.2}}' \
    $* > '$EDEN_ROOT/logs/g1_train.log' 2>&1"
