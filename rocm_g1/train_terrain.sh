#!/usr/bin/env bash
# G1 humanoid velocity tracking on rough terrain (pyramid stairs up/down, slopes, random bumps, waves).
# Runs as a systemd --user service (unit eden-terrain):
#   ./train_terrain.sh                                  -> from scratch (ITERS=10000)
#   ITERS=2000 ./train_terrain.sh --checkpoint X.pt     -> 2000 more iterations from X
#   systemctl --user stop eden-terrain | tail -f "$EDEN_ROOT/logs/terrain_train.log"
#
# Changes vs. Eden's velocity_tracking_terrain task:
#   - eden_ext/terrain_ext.py (loaded through eden_ext/train_ext.py, no change to Eden itself):
#       * terrain curriculum: robots start on the easiest rows and are promoted/demoted by walked distance.
#         Stock Eden spawned all 4096 robots at the same spot in the middle of the map.
#       * foot slip penalty that detects contact from contact forces. Eden's FeetSlip uses foot z < 5 cm in
#         world frame, so it never fires on a raised platform or a stair.
#       * swing-foot clearance measured against the ground under the foot instead of world z = 0.
#   - out_of_terrain_bounds margin 3 m -> 1 m (the easiest row is at the map edge) and walking into the map
#     edge does not count as failing the level.
#   - height-scan noise +-0.10 m -> +-0.02 m (SCANNOISE). +-10 cm is larger than the 2-10 cm stair steps; at
#     iteration 2700 the policy walked stairs exactly as well with the scan blanked out, i.e. it treated them
#     as a ramp and placed 66-80% of its footfalls on step edges.
#   - the flat-ground reward recipe from train_g1.sh (init_std 0.6, tracking 3 / std 0.8, step reward, ...).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"; EDEN_ROOT="$(dirname "$HERE")"
export ITERS="${ITERS:-10000}"
mkdir -p "$EDEN_ROOT/logs"
FEET='[left_ankle_roll_link, right_ankle_roll_link]'
R='_option_module_: eden.options.managers.rewards, _option_class_: RewardTermOptions'
systemctl --user reset-failed eden-terrain 2>/dev/null || true
exec systemd-run --user --unit=eden-terrain --working-directory="$HERE" \
  systemd-inhibit --what=idle:sleep --why="G1 terrain training" \
  bash -c "source ./activate.sh && cd \"\$EDEN_ROOT\" && exec python \"\$ROCM_G1/eden_ext/train_ext.py\" train --task velocity_tracking_terrain --run_name g1_terrain \
    --override 'env_options: {cuda_graph_options: null}' \
    --override 'runner_options: {max_iterations: $ITERS, actor: {distribution_cfg: {init_std: 0.6}}}' \
    --override 'reward_options: {action_rate_l2: {weight: -0.03}, action_rate_l2_smooth: {weight: -0.01}, track_linear_velocity: {weight: 3.0, params: {std: ${LINSTD:-0.8}}}, track_angular_velocity: {weight: ${ANGW:-2.0}, params: {std: 0.5}}, pose: {weight: ${POSE:-1.0}}, foot_slip: {$R, name: feet_slip_contact, weight: -1.0, entity_name: robot, command_name: velocity_command, feet_link_names: $FEET}, foot_clearance: {$R, name: feet_clearance_terrain, weight: -2.0, entity_name: robot, command_name: velocity_command, target_height: 0.1, feet_link_names: $FEET}, feet_air_time: {$R, name: feet_air_time, weight: ${AIR:-50}, entity_name: robot, command_name: velocity_command, command_threshold: 0.05, target_s: 0.1, feet_link_names: $FEET}}' \
    --override 'event_options: {reset_base: {_option_module_: eden.options.managers.events, _option_class_: EventTermOptions, name: reset_base_terrain_curriculum, mode: reset, params: {entity_name: robot, max_init_level: ${INITLVL:-1}}}}' \
    --override 'command_options: {velocity_command: {rel_standing_envs: 0.2}}' \
    --override 'observation_options: {policy: {height_scan: {noise: {n_min: -${SCANNOISE:-0.02}, n_max: ${SCANNOISE:-0.02}}}}}' \
    --override 'termination_options: {out_of_terrain_bounds: {params: {margin: 1.0}}}' \
    $* > '$EDEN_ROOT/logs/terrain_train.log' 2>&1"
