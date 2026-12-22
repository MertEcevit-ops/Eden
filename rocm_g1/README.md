# Eden on an AMD RX 9070 XT (ROCm) — Unitree G1 locomotion

This branch of my fork of [embodied-ai-nexus/Eden](https://github.com/embodied-ai-nexus/Eden) adds the setup,
scripts and small extensions I used to train the Unitree G1 humanoid with Eden on an **AMD Radeon RX 9070 XT**.
Everything lives in `rocm_g1/`; Eden itself is unchanged (based on upstream commit `766b42b`).
Eden is Apache-2.0 licensed, and so is this folder.

<p>
<img src="media/g1_flat_demo_turns.gif" width="360" alt="G1 walking and turning on flat ground">
<img src="media/g1_terrain_iter2000.gif" width="360" alt="G1 climbing pyramid stairs">
</p>

Videos (H.264, small): [flat: walk + turns](media/g1_flat_demo_turns.mp4) ·
[flat: full command test](media/g1_flat_full_test.mp4) ·
[rough terrain, mid-training (iter 2000)](media/g1_terrain_iter2000.mp4)

## Machine

| | |
|---|---|
| GPU | AMD Radeon RX 9070 XT, 16 GB (gfx1201, RDNA 4) |
| CPU / RAM | Ryzen 7 7800X3D / 32 GB |
| OS | Pop!_OS 24.04, kernel 7.2 |
| ROCm | 7.2.0 (system install) |
| PyTorch | 2.14.1+rocm7.2, torchvision 0.29.1+rocm7.2 |
| Simulator | genesis-world 1.7.0 (`gs.amdgpu` backend via quadrants 1.6.0), rsl-rl-lib 6.1.0 |

Throughput with 4096 parallel envs: Go2 `move_forward` ~137k steps/s; G1 flat ~33k steps/s (2.7 s/iteration,
~11.6 GB VRAM); G1 rough terrain ~25k steps/s (~3.8 s/iteration).

## Install

```bash
git clone -b rocm-rx9070xt-g1 https://github.com/MertEcevit-ops/Eden && cd Eden
python3.12 -m venv .venv && source .venv/bin/activate && pip install uv
uv pip install -e . -c rocm_g1/setup/constraints-rocm.txt --extra-index-url https://download.pytorch.org/whl/rocm7.2
uv pip install viser imgui-bundle plyfile onnx onnxruntime pynput -c rocm_g1/setup/constraints-rocm.txt
source rocm_g1/activate.sh && eden list
```
`setup/requirements-lock.txt` has the exact versions of everything in the venv. Use `VENV=/path/to/venv` if the
venv is somewhere else.

### AMD / ROCm gotchas
- **Don't use `uv sync` / `uv run`** in the Eden checkout: they resolve the CUDA build of torch.
- **CUDA graphs crash on ROCm** (`hipErrorStreamCaptureImplicit`). Every script here passes
  `--override 'env_options: {cuda_graph_options: null}'`; add it yourself when calling `eden train` directly.
- **`QD_DEVICE_MEMORY_GB`**: the Genesis AMD backend pre-allocates its own VRAM pool and the default is too small
  ("Out of AMDGPU pre-allocated memory"). `activate.sh` sets 8 GB, which leaves room for PyTorch on a 16 GB card.
- `HIP_VISIBLE_DEVICES=0` hides the CPU's integrated GPU.
- `activate.sh` unsets `PYTHONPATH` / `LD_LIBRARY_PATH`; on my machine ROS/CARLA paths from `.bashrc` broke numpy.
- CPU and GPU rollouts agree to ~1e-7, so ROCm itself was not a source of training problems.
- Not usable without CUDA: the Gaussian-splat tasks (`polaris_*`) and Nyx.

## Flat ground: G1 velocity tracking (`velocity_tracking_flat`)

```bash
rocm_g1/play_keyboard.sh   # bundled checkpoints/g1_flat_model_11001.pt; W/S, A/D, Q/E
```

Result after 11001 iterations, 16 robots per command, 10 s each, pushes off (`tools/g1_eval_flat.py`):

| Command | Achieved | | Command | Achieved |
|---|---|---|---|---|
| forward 1.0 m/s | 0.93 m/s | | sideways 0.4 m/s | 0.28–0.33 m/s |
| forward 0.5 m/s | 0.35 m/s | | turn left 0.5 rad/s | 0.30 rad/s |
| backward 0.5 m/s | 0.37 m/s | | turn right 0.5 rad/s | 0.19 rad/s |

No falls. Stance foot slip is 0.02–0.17 m/s. The robot stands still with zero commands. Known weak spots: right
turns are slower than left turns, and at speed the robot walks with its heels slightly raised.

How it got there (`train_g1.sh`; each stage resumes from the previous checkpoint):

| Iterations | What happened | Change for the next stage |
|---|---|---|
| run 1: 0–1500 | Eden defaults: first learned to throw itself over (init_std 1.0); with init_std 0.4 it learned to stand still | init_std 0.6, lower action-rate penalties, linear tracking weight 3 / std 0.8 |
| run 2: 0–2700 (from scratch) | Walked (0.58 m/s at a 1.0 command), but dragged its feet: 3.8 cm lift, 0.44 m/s slip | `feet_air_time` step reward, foot slip −0.1 → −1.0 (`AIR=80 LINSTD=0.8 POSE=1.0`) |
| 2700–4500 | Real stepping gait (0.90 m/s at 1.0), but it stepped in place while standing | `AIR=50` for this stage, then `AIR=20 LINSTD=0.6 POSE=2.0` (script defaults) |
| 4500–10001 | Calm standing; in-place turning weak, worst to the right (0.10 at 0.5 rad/s) | `ANGW=4.0` (a sharper `ANGSTD=0.25` was tried first and made it stop turning entirely) |
| 10001–11001 | Final model above | — |

## Rough terrain (`velocity_tracking_terrain`), in progress

`train_terrain.sh` runs Eden's terrain task with the terrain ladder from mjlab (10 difficulty rows: pyramid stairs up and down to
10 cm steps, slopes, random bumps, waves; 187-point height scan). `eden_ext/terrain_ext.py` registers three terms on
top of Eden, and `eden_ext/train_ext.py` imports it before running the normal `eden` CLI:

- **Terrain curriculum.** Stock Eden spawns all robots at the same spot in the middle of the map. Here each robot
  starts on the easiest rows and moves up or down a level based on how far it walked.
- **Contact-based foot slip.** Eden's `FeetSlip` decides stance with foot z < 5 cm in the world frame, so it never
  fires on a stair or platform. This version uses the contact force instead.
- **Terrain-relative foot clearance.** Swing height is measured above the ground under the foot, not above z = 0.

Finding at iteration 2700, from `tools/g1_stairs_test.py` at level 5 (5.6 cm steps): the policy climbed stairs
just as well with the height scan **blanked out** (2.52 m vs. 2.68 m in 6 s). The slope, on the other hand,
made all 12 robots fall without the scan. 66–80% of footfalls landed on a step edge, so the robot was treating
stairs as a ramp. The cause is Eden's default ±10 cm uniform noise on the scan, which is larger than the steps
themselves. Training continues from 2700 with ±2 cm (`SCANNOISE=0.02`).

## Tools

```bash
python rocm_g1/tools/g1_eval_flat.py MODEL.pt                        # velocity tracking + gait metrics
python rocm_g1/tools/g1_stairs_test.py MODEL.pt normal|blind [LEVEL] # does the policy use the height scan?
python rocm_g1/tools/g1_demo.py MODEL.pt out.mp4 [demo|full]         # flat-ground video, fixed command plan
python rocm_g1/tools/g1_terrain_video.py MODEL.pt out.mp4 [LEVEL]    # walk across six terrain types
python rocm_g1/tools/shrink_video.py in.mp4 out.mp4                  # 720p / 25 fps / H.264
```
All of them run on the CPU backend, so they can run next to a GPU training job. Run them from the Eden root
after `source rocm_g1/activate.sh`. `train.sh`, `play.sh` and `tensorboard.sh` are thin wrappers around `eden`
for any task. The two training scripts start a `systemd --user` service, so training survives closing the terminal.
