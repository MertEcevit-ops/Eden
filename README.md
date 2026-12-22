# G1 humanoid locomotion with Eden on an AMD RX 9070 XT

I used [**Eden**](https://github.com/embodied-ai-nexus/Eden) (Genesis-based robot learning framework) to train the
**Unitree G1** humanoid with reinforcement learning (PPO) on my own PC, with an **AMD Radeon RX 9070 XT** (16 GB,
ROCm 7.2) instead of an NVIDIA GPU. The policy takes a velocity command (forward/back, sideways, turn) and drives all
29 joints at 50 Hz.

<p>
<img src="rocm_g1/media/g1_flat_demo_turns.gif" width="380" alt="G1 walking and turning on flat ground">
<img src="rocm_g1/media/g1_terrain_iter2000.gif" width="380" alt="G1 climbing pyramid stairs">
</p>

**What I trained**
- **Flat ground** (`velocity_tracking_flat`): 11k iterations, 4096 parallel robots. The robot walks at up to
  0.93 m/s for a 1.0 m/s command, walks backwards and sideways, turns, and never falls in evaluation. It can be
  driven with the keyboard (W/S, A/D, Q/E).
  Getting there took several fixes to Eden's default rewards: the robot first learned to fall over, then to stand
  still, then to drag its feet, and then could barely turn.
- **Rough terrain** (`velocity_tracking_terrain`, in progress): stairs up/down, slopes, bumps and waves with a
  height scan. I added a terrain curriculum and terrain-aware foot rewards. I also found that the default scan noise
  (±10 cm) hid the stair steps, so the robot walked stairs as if they were ramps.

Videos: [walk + turns](rocm_g1/media/g1_flat_demo_turns.mp4) ·
[full command test](rocm_g1/media/g1_flat_full_test.mp4) ·
[rough terrain, mid-training](rocm_g1/media/g1_terrain_iter2000.mp4)

**Details, setup on AMD/ROCm, results and scripts: [`rocm_g1/`](rocm_g1/README.md).** Everything I added is in that
folder. The rest of this repository is upstream Eden, unchanged.

Eden's own documentation: [upstream README](https://github.com/embodied-ai-nexus/Eden#readme). License: Apache-2.0 (see [LICENSE](LICENSE)).
