"""Does the policy actually use the height scan on stairs? (CPU)

    cd <eden root> && python rocm_g1/tools/g1_stairs_test.py MODEL.pt MODE [LEVEL=5]

MODE: normal | noiseless (height-scan noise off; note eval mode already disables observation noise)
      | blind (every scan point reports the height under the robot, i.e. the scan shows flat ground)
12 robots per cell walk at 0.6 m/s for 6 s on climbing stairs, descending stairs and a climbing slope.
Per cell: mean distance (target 3.6 m), falls, median swing clearance above the ground under the foot,
% of touchdowns with toe/heel ground height differing by >2.5 cm (foot on a step edge), stance slip.
If "blind" walks the stairs as well as "normal", the policy is not using the scan for the steps.
"""
import tempfile, sys, os, math, eden as en, genesis as gs, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eden_ext"))
import terrain_ext  # noqa
from eden.tasks import TASK_REGISTRY
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper
from eden.managers.terms.observations.locomotion import GridScanDots
from rsl_rl.runners import OnPolicyRunner
mode = sys.argv[2]; lvl = int(sys.argv[3]) if len(sys.argv) > 3 else 5
if mode == "blind":
    orig = GridScanDots.compute
    def blind(self, *a, **k):
        out = orig(self, *a, **k); nx, ny = len(self.measured_points_x), len(self.measured_points_y)
        o = out.view(out.shape[0], nx, ny); return o[:, nx // 2: nx // 2 + 1, ny // 2: ny // 2 + 1].expand_as(o).reshape(out.shape).clone()
    GridScanDots.compute = blind
en.init(backend=gs.cpu, log_root_path=os.path.join(tempfile.gettempdir(), "eden_rocm_g1", f"stairs_{mode}"))
CELLS = [(4, "stairs_up"), (2, "stairs_down"), (7, "slope_up")]; k = 12
c = TASK_REGISTRY.build("velocity_tracking_terrain"); c.env_options.num_envs = k * len(CELLS); c.env_options.episode_length_s = 1e5
c.env_options.cuda_graph_options = None; c.runner_options.logger = "tensorboard"
for t in ("push_robot", "reset_base"): c.event_options.disable_term(t)
c.termination_options.disable_term("out_of_terrain_bounds")
if mode == "noiseless": c.observation_options.policy.height_scan.noise = None
e = RslRlVecEnvWrapper.from_config(c, eval_mode=True); u = e.unwrapped
r = OnPolicyRunner(e, e.runner_dict, log_dir=None, device=e.runner_dict["device"]); r.load(sys.argv[1]); p = r.get_inference_policy(device=gs.device)
cmdt = u.command_manager.get_term("velocity_command"); rb = u.entities["robot"]; ter = u.entities["terrain"]; O = ter.subterrain_origins
fi = rb.find_named_links_idx_local([".*ankle_roll.*"])[1]
N = k * len(CELLS); cols = torch.tensor([cc for cc, _ in CELLS]).repeat_interleave(k)
dpos, dquat = rb.get_default_root_pose(); start = O[lvl, cols, :2].clone()
pos = dpos.clone(); pos[:, :2] = start; pos[:, 2] += O[lvl, cols, 2] + 0.03
yaw = torch.rand(N) * 2 * math.pi; q = torch.stack([torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)], 1)
rb.set_quat(q, relative=True); rb.set_pos(pos, relative=True)
def gh(xy): return ter.get_height(xy.view(N, 1, -1, 2)).view(N, -1)
o = e.get_observations(); fell = torch.zeros(N, dtype=torch.bool); swing_max = torch.zeros(N, 2); clear = [[] for _ in range(N)]
last_c = torch.ones(N, 2, dtype=torch.bool); edge = torch.zeros(N); lands = torch.zeros(N); slip = torch.zeros(N); sn = torch.zeros(N)
with torch.no_grad():
    for i in range(350):
        cmdt.vel_command_b[:] = torch.tensor([0.6, 0, 0]) if i >= 50 else 0
        o, _, d, _ = e.step(p(o)); fell |= d.bool()
        if i < 60: continue
        fp = rb.get_links_pos(ls_idx_local=fi); fq = rb.get_links_quat(ls_idx_local=fi)
        fy = torch.atan2(2 * (fq[..., 0] * fq[..., 3] + fq[..., 1] * fq[..., 2]), 1 - 2 * (fq[..., 2] ** 2 + fq[..., 3] ** 2))
        dirv = torch.stack([torch.cos(fy), torch.sin(fy)], -1)
        toe = fp[..., :2] + 0.12 * dirv; heel = fp[..., :2] - 0.06 * dirv
        g = gh(torch.cat([fp[..., :2], toe, heel], 1)); gc, gt, ghh = g[:, :2], g[:, 2:4], g[:, 4:6]
        h = fp[..., 2] - torch.maximum(gc, torch.maximum(gt, ghh))
        con = rb.get_links_net_contact_force()[:, fi].norm(dim=-1) > 2
        swing_max = torch.where(con, swing_max, torch.maximum(swing_max, h))
        td = con & ~last_c
        for n_, f_ in td.nonzero().tolist(): clear[n_].append(swing_max[n_, f_].item())
        swing_max[td] = 0
        edge += (td & ((gt - ghh).abs() > 0.025)).float().sum(1); lands += td.float().sum(1)
        v = rb.get_links_vel(ls_idx_local=fi)[..., :2].norm(dim=-1); slip += (v * con).sum(1); sn += con.float().sum(1)
        last_c = con
dist = (rb.get_pos()[:, :2] - start).norm(dim=1)
for j, (cc, name) in enumerate(CELLS):
    s = slice(j * k, (j + 1) * k); ok = ~fell[s]
    cl = torch.tensor([x for n_ in range(j * k, (j + 1) * k) for x in clear[n_]] or [0.0])
    print(f"RES {mode:10s} {name:12s} level {lvl} | distance {dist[s][ok].mean().item() if ok.any() else 0:.2f} m (target 3.6) | fell {int((~ok).sum())}/{k} | "
          f"median clearance {cl.median().item()*100:.1f} cm | edge touchdowns {100*edge[s].sum().item()/max(1,lands[s].sum().item()):.0f}% | "
          f"stance slip {(slip[s].sum()/sn[s].sum()).item():.2f} m/s", flush=True)
