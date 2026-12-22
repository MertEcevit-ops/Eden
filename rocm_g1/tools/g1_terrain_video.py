"""Record a G1 rough-terrain video (CPU): the robot walks forward at 0.6 m/s for 6 s on several terrain cells.

    cd <eden root> && python rocm_g1/tools/g1_terrain_video.py MODEL.pt OUT.mp4 [LEVEL=5]

Cells (columns of the terrain grid): flat, pyramid stairs (centre on top -> descending), inverted pyramid stairs
(centre at the bottom -> climbing), pyramid slope, random bumps, waves.
"""
import tempfile, sys, os, eden as en, genesis as gs, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eden_ext"))
import terrain_ext  # noqa
from eden.tasks import TASK_REGISTRY
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper
from eden.options.camera import CameraOptions
from rsl_rl.runners import OnPolicyRunner
lvl = int(sys.argv[3]) if len(sys.argv) > 3 else 5
en.init(backend=gs.cpu, log_root_path=os.path.join(tempfile.gettempdir(), "eden_rocm_g1", "video"))
c=TASK_REGISTRY.build("velocity_tracking_terrain"); c.env_options.num_envs=1; c.env_options.episode_length_s=1e5
c.env_options.cuda_graph_options=None; c.runner_options.logger="tensorboard"
for t in ("push_robot","reset_base","reset_dofs"): c.event_options.disable_term(t)
c.termination_options.disable_term("out_of_terrain_bounds") if hasattr(c.termination_options,"disable_term") else None
c.cameras_options.camera=CameraOptions(cam_pos=(1.6,-2.4,1.4),cam_lookat=(0,0,0.6),cam_resolution=(1280,720),follow_entity_name="robot")
e=RslRlVecEnvWrapper.from_config(c,eval_mode=True); u=e.unwrapped
r=OnPolicyRunner(e,e.runner_dict,log_dir=None,device=e.runner_dict["device"]); r.load(sys.argv[1]); p=r.get_inference_policy(device=gs.device)
t=u.command_manager.get_term("velocity_command"); cam=u.cameras["camera"]; rb=u.entities["robot"]; ter=u.entities["terrain"]
O=ter.subterrain_origins
segs=[(1,"flat"),(2,"pyramid stairs"),(4,"inverted pyramid stairs"),(6,"pyramid slope"),(8,"random bumps"),(9,"waves")]
dpos,dquat=rb.get_default_root_pose()
o=e.get_observations(); cam.start_recording(sys.argv[2], fps=round(1/e.dt))
with torch.no_grad():
    for col,name in segs:
        cz=O[lvl,col,2].item(); ez=ter.get_height(O[lvl,col,:2].view(1,1,1,2)+torch.tensor([3.5,0.0]))[0,0,0].item()
        print(f"[seg] {name}: centre z {cz:.2f}, z 3.5 m ahead {ez:.2f} -> {'climb' if ez>cz+0.05 else 'descent' if ez<cz-0.05 else 'level'}", flush=True)
        pos=dpos.clone(); pos[0,:2]=O[lvl,col,:2]; pos[0,2]+=cz+0.03
        rb.set_quat(dquat, relative=True); rb.set_pos(pos, relative=True); rb.zero_all_dofs_velocity()
        rb.set_dofs_pos(rb.default_dofs_pos.clone())
        fell=False
        for i in range(int(7/e.dt)):
            cmd=(0,0,0) if i<int(1/e.dt) else (0.6,0,0)
            t.vel_command_b[0,:]=torch.tensor(cmd); o,_,d,_=e.step(p(o)); cam.render_rgb()
            if d[0] and not fell: fell=True; print(f"[seg] {name}: fell / reset at t={i*e.dt:.1f}s", flush=True)
        q=rb.get_pos()[0]; print(f"[seg] {name}: {torch.norm(q[:2]-O[lvl,col,:2]).item():.1f} m from start, fell={fell}", flush=True)
cam.stop_recording()
