"""Record a G1 flat-ground video driven by a fixed command plan (CPU backend, does not disturb GPU training).

    cd <eden root> && python rocm_g1/tools/g1_demo.py MODEL.pt OUT.mp4 [demo|full]

demo: stand -> walk straight 0.8 m/s -> walk + turn right -> walk + turn left -> stand   (19 s)
full: stand -> 0.5 -> 1.0 m/s -> stand -> backwards -> sideways -> turn in place -> stand (23 s)
"""
import os, tempfile, sys, eden as en, genesis as gs, torch
from eden.tasks import TASK_REGISTRY
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper
from eden.options.camera import CameraOptions
from rsl_rl.runners import OnPolicyRunner
en.init(backend=gs.cpu, log_root_path=os.path.join(tempfile.gettempdir(), "eden_rocm_g1", "video"))
c=TASK_REGISTRY.build("velocity_tracking_flat"); c.env_options.num_envs=1; c.env_options.episode_length_s=1e5
c.env_options.cuda_graph_options=None; c.runner_options.logger="tensorboard"
for t in ("push_robot","reset_base","reset_dofs"): c.event_options.disable_term(t)
c.cameras_options.camera=CameraOptions(cam_pos=(1.3,-2.0,1.15),cam_lookat=(0,0,0.65),cam_resolution=(1280,720),follow_entity_name="robot")
e=RslRlVecEnvWrapper.from_config(c,eval_mode=True); u=e.unwrapped
r=OnPolicyRunner(e,e.runner_dict,log_dir=None,device=e.runner_dict["device"]); r.load(sys.argv[1]); p=r.get_inference_policy(device=gs.device)
t=u.command_manager.get_term("velocity_command"); cam=u.cameras["camera"]
# ((vx m/s, vy m/s, yaw rate rad/s), seconds)
PLANS={"demo":[((0,0,0),1.5),((0.8,0,0),6),((0.5,0,-0.5),5),((0.5,0,0.5),5),((0,0,0),1.5)],
       "full":[((0,0,0),2),((0.5,0,0),4),((1.0,0,0),4),((0,0,0),2),((-0.5,0,0),3),((0,0.4,0),3),((0,0,0.6),3),((0,0,0),2)]}
plan=PLANS[sys.argv[3] if len(sys.argv)>3 else "demo"]
o=e.get_observations(); cam.start_recording(sys.argv[2], fps=round(1/e.dt))
with torch.no_grad():
    for cmd,secs in plan:
        for _ in range(int(secs/e.dt)):
            t.vel_command_b[0,:]=torch.tensor(cmd,device=gs.device); o,*_=e.step(p(o)); cam.render_rgb()
cam.stop_recording()
