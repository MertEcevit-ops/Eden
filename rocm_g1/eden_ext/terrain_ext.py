"""Terrain terms registered on top of Eden without modifying it (G1 rough-terrain training).

Import this module before the config is parsed (eden_ext/train_ext.py does that), then refer to the terms by
name from ``--override`` YAML.

- reset_base_terrain_curriculum: places each robot on a terrain cell (row = difficulty level, column = terrain
  type). At the end of an episode a robot that walked more than half a cell moves one level up, one that walked
  less than half of its commanded distance moves one level down (legged_gym / mjlab rule). Robots that clear the
  top level are sent to a random level.
- feet_slip_contact: foot slip penalty that detects stance from contact forces (not from foot height), so it also
  works on stairs and platforms.
- feet_clearance_terrain: swing-foot clearance measured against the ground under the foot.
"""

from __future__ import annotations

import torch

from eden.managers.event_manager import EVENT_TERM_REGISTRY
from eden.utils.misc import env_indices, sanitize_envs_idx
from eden.managers.reward_manager import REWARD_TERM_REGISTRY, RewardTerm
from eden.managers.terms.utils import resolve_link_idx
from genesis.utils.geom import xyz_to_quat, transform_quat_by_quat

_STATE = "_terrain_curriculum_state"


def _feet_ground_height(terrain, feet_xy: torch.Tensor) -> torch.Tensor:
    """(N, F, 2) world xy -> (N, F) ground height."""
    return terrain.get_height(feet_xy.unsqueeze(1)).squeeze(1)


@EVENT_TERM_REGISTRY.register()
def reset_base_terrain_curriculum(
    env,
    envs_idx,
    *,
    entity_name: str = "robot",
    terrain_entity_name: str = "terrain",
    command_name: str = "velocity_command",
    max_init_level: int = 1,
    yaw_range: tuple[float, float] = (-3.14, 3.14),
    pos_x_range: tuple[float, float] = (-1.0, 1.0),  # relative to the cell center
    pos_y_range: tuple[float, float] = (-1.0, 1.0),
    pos_z_range: tuple[float, float] = (0.01, 0.05),
    log_every: int = 2000,
    edge_margin: float = 1.0,  # should match the out_of_terrain_bounds margin
):
    robot = env.get_entity(entity_name)
    terrain = env.entities[terrain_entity_name]
    origins = terrain.subterrain_origins  # (rows=levels, cols=types, 3)
    rows, cols = origins.shape[:2]
    n = env.num_envs
    dev = env.device

    idx = env_indices(sanitize_envs_idx(envs_idx, n))
    idx = torch.arange(n, device=dev)[idx] if isinstance(idx, slice) else torch.as_tensor(idx, device=dev).long().flatten()
    if idx.numel() == 0:
        return

    st = getattr(env, _STATE, None)
    if st is None:
        st = {
            "level": torch.randint(0, max_init_level + 1, (n,), device=dev),
            "type": torch.randint(0, cols, (n,), device=dev),
            "start": torch.zeros(n, 2, device=dev),
            "started": torch.zeros(n, dtype=torch.bool, device=dev),
            "calls": 0,
        }
        setattr(env, _STATE, st)
    else:
        # Level update for the robots whose episode just ended.
        # By the time reset events run, Eden has already moved the robot back to its default pose, so use the
        # position from the last step instead (FeetSlipContact records it every step).
        last = getattr(env, "_terrain_last_xy", None)
        if last is None:
            raise RuntimeError("reset_base_terrain_curriculum needs the feet_slip_contact reward term (it tracks the base position)")
        pos_xy = last[idx]
        dist = torch.norm(pos_xy - st["start"][idx], dim=1)
        sub_x = float((origins[1, 0, 0] - origins[0, 0, 0]).abs()) if rows > 1 else 8.0
        cmd = env.command_manager.get_term(command_name).command
        need = torch.norm(cmd[idx, :2], dim=1) * env.max_episode_length_s * 0.5
        up = dist > sub_x / 2
        # A robot that walked into the map edge (out_of_terrain_bounds) has not failed the level.
        x0, x1, y0, y1 = terrain.bounds
        m = edge_margin + 0.3
        near_edge = (pos_xy[:, 0] < x0 + m) | (pos_xy[:, 0] > x1 - m) | (pos_xy[:, 1] < y0 + m) | (pos_xy[:, 1] > y1 - m)
        down = (dist < need) & ~up & ~near_edge
        lvl = st["level"][idx] + up.long() - down.long()
        lvl = torch.where(st["started"][idx], lvl, st["level"][idx])
        lvl = torch.where(lvl >= rows, torch.randint(0, rows, lvl.shape, device=dev), lvl).clamp(min=0)
        st["level"][idx] = lvl

    cell = origins[st["level"][idx], st["type"][idx]]  # (k, 3)
    default_pos, default_quat = robot.get_default_root_pose()
    k = idx.numel()
    lo = torch.tensor([pos_x_range[0], pos_y_range[0], pos_z_range[0]], device=dev)
    hi = torch.tensor([pos_x_range[1], pos_y_range[1], pos_z_range[1]], device=dev)
    off = lo + torch.rand(k, 3, device=dev) * (hi - lo)
    new_pos = default_pos[idx].clone()
    new_pos[:, :2] = cell[:, :2] + off[:, :2]
    new_pos[:, 2] = default_pos[idx, 2] + cell[:, 2] + off[:, 2]
    yaw = yaw_range[0] + torch.rand(k, device=dev) * (yaw_range[1] - yaw_range[0])
    rpy = torch.zeros(k, 3, device=dev)
    rpy[:, 2] = yaw
    new_quat = transform_quat_by_quat(default_quat[idx], xyz_to_quat(rpy, rpy=True))

    robot.set_quat(new_quat, envs_idx=idx, relative=True)
    robot.set_pos(new_pos, envs_idx=idx, relative=True)
    st["start"][idx] = new_pos[:, :2]
    st["started"][idx] = True

    st["calls"] += 1
    if log_every and st["calls"] % log_every == 0:
        lv = st["level"].float()
        print(f"[terrain_curriculum] mean_level={lv.mean().item():.2f} max={int(lv.max().item())} "
              f"frac_top_half={(lv >= rows / 2).float().mean().item():.2f}", flush=True)


@REWARD_TERM_REGISTRY.register()
class FeetSlipContact(RewardTerm):
    """Foot slip penalty; stance = net contact force on the foot link > threshold. Use a NEGATIVE weight."""

    entity_name: str = "robot"
    feet_link_names: list[str] = []
    command_name: str = ""
    command_threshold: float = 0.1
    contact_force_threshold: float = 2.0
    contact_height_threshold: float = 0.05  # unused; accepted because --override merges into Eden's FeetSlip params

    def build(self) -> None:
        self._robot = self.resolve_entity(self.entity_name)
        self._command = self._env.command_manager.get_term(self.command_name)
        self._idx = resolve_link_idx(self._robot, self.feet_link_names, self.device, term=type(self).__name__,
                                     field="feet_link_names")

    def compute(self) -> torch.Tensor:
        self._env._terrain_last_xy = self._robot.get_pos()[:, :2].clone()  # for the terrain curriculum
        f = self._robot.get_links_net_contact_force()[:, self._idx]
        contact = (torch.norm(f, dim=-1) > self.contact_force_threshold).float()
        v = self._robot.get_links_vel(ls_idx_local=self._idx)[:, :, :2]
        cost = torch.sum(torch.sum(v * v, dim=-1) * contact, dim=1)
        c = self._command.command
        active = ((torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])) > self.command_threshold).float()
        return cost * active


@REWARD_TERM_REGISTRY.register()
class FeetClearanceTerrain(RewardTerm):
    """Like Eden's FeetClearance, but the height is taken relative to the ground under the foot. Use a NEGATIVE weight."""

    entity_name: str = "robot"
    terrain_entity_name: str = "terrain"
    feet_link_names: list[str] = []
    target_height: float = 0.1
    command_name: str = ""
    command_threshold: float = 0.1

    def build(self) -> None:
        self._robot = self.resolve_entity(self.entity_name)
        self._terrain = self._env.entities[self.terrain_entity_name]
        self._command = self._env.command_manager.get_term(self.command_name)
        self._idx = resolve_link_idx(self._robot, self.feet_link_names, self.device, term=type(self).__name__,
                                     field="feet_link_names")

    def compute(self) -> torch.Tensor:
        p = self._robot.get_links_pos(ls_idx_local=self._idx)
        v = self._robot.get_links_vel(ls_idx_local=self._idx)
        h = p[:, :, 2] - _feet_ground_height(self._terrain, p[:, :, :2])
        cost = torch.sum(torch.abs(h - self.target_height) * torch.norm(v[:, :, :2], dim=-1), dim=1)
        c = self._command.command
        active = ((torch.norm(c[:, :2], dim=1) + torch.abs(c[:, 2])) > self.command_threshold).float()
        return cost * active
