"""Flat-ground evaluation of a G1 velocity-tracking checkpoint (CPU backend, pushes off).

    cd <eden root> && python rocm_g1/tools/g1_eval_flat.py MODEL.pt [LOGDIR]

For each command (vx, vy, wz) it runs 16 robots for 10 s and prints
  EV   commanded vs. achieved velocity and falls per robot
  GAIT p95 foot lift (cm), % of time a foot is >2 cm above its standing height, stance slip (m/s),
       lift-offs per second per foot, % of time both feet are up.
Note: "up" is ankle-link height, so heel-up toe-off stance also counts as "up".
"""
import os, tempfile
import sys, eden as en, genesis as gs, torch
from eden.tasks import TASK_REGISTRY
from eden.envs.wrappers.rsl_rl_env import RslRlVecEnvWrapper
from eden.utils.geom import quat_apply_yaw
from rsl_rl.runners import OnPolicyRunner
en.init(backend=gs.cpu, log_root_path=sys.argv[2] if len(sys.argv) > 2 else os.path.join(tempfile.gettempdir(), "eden_rocm_g1", "eval_flat"))
c=TASK_REGISTRY.build("velocity_tracking_flat"); C=[(0,0,0),(.5,0,0),(1,0,0),(-.5,0,0),(0,.4,0),(0,0,.5)]; k=16
c.env_options.num_envs=k*len(C); c.env_options.cuda_graph_options=None; c.env_options.episode_length_s=1e5; c.runner_options.logger="tensorboard"
c.event_options.disable_term("push_robot")
e=RslRlVecEnvWrapper.from_config(c,eval_mode=True); u=e.unwrapped
r=OnPolicyRunner(e,e.runner_dict,log_dir=None,device=e.runner_dict["device"]); r.load(sys.argv[1]); p=r.get_inference_policy(device=gs.device)
t=u.command_manager.get_term("velocity_command"); rb=u.entities["robot"]
cmd=torch.tensor(C,device=gs.device,dtype=torch.float32).repeat_interleave(k,0); o=e.get_observations(); fi=rb.find_named_links_idx_local([".*ankle_roll.*"])[1]; HZ=[];SP=[]
S=0;F=torch.zeros(len(cmd),device=gs.device);n=0
with torch.no_grad():
    for i in range(500):
        t.vel_command_b[:]=cmd; o,_,d,_=e.step(p(o)); F+=d.float()
        if i>=100:
            q=rb.get_quat().clone(); q[:,1:]*=-1; v=quat_apply_yaw(q,rb.get_vel(frame="world")); w=rb.get_ang(frame="world") if hasattr(rb,"get_ang") else v*0
            fp=rb.get_links_pos(ls_idx_local=fi); HZ.append(fp[...,2].clone()); SP.append(rb.get_links_vel(ls_idx_local=fi)[...,:2].norm(dim=-1).clone())
            S=S+torch.cat([v[:,:2],w[:,2:3]],1); n+=1
S/=n
for i,x in enumerate(C): m=S[i*k:(i+1)*k].mean(0).tolist(); print("EV cmd",x,"actual vx %.2f vy %.2f wz %.2f"%tuple(m),"falls/robot10s %.2f"%F[i*k:(i+1)*k].mean().item())

H=torch.stack(HZ);V=torch.stack(SP);H0=H[:,:k].median()
for i,x in enumerate(C):
    h=H[:,i*k:(i+1)*k]-H0;v=V[:,i*k:(i+1)*k];up=h>0.02
    on=~up; steps=((up[1:]&~up[:-1]).float().sum(0)/(len(h)*0.02)).mean().item()
    print("GAIT",x,"max_lift_cm p95 %.1f"%(h.flatten().quantile(.95).item()*100),"air%% %.0f"%(up.float().mean().item()*100),"slip m/s %.2f"%((v*on).sum()/on.sum()).item(),"steps/s/foot %.2f"%steps,"flight%% %.0f"%(up.all(-1).float().mean().item()*100))
