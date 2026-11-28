"""Dribbling task rewards, after JOGA Table V (dribbling column)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")
_BALL_CFG = SceneEntityCfg("ball")


def _ball_pos_b(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot: Entity = env.scene["robot"]
  ball: Entity = env.scene["ball"]
  rel_w = ball.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), rel_w)


def _touch_weight(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Foot-only dribbling: see ``BallVelocityCommandCfg.dribble_leg_sensor``."""
  term = env.command_manager.get_term(command_name)
  weight = getattr(term, "touch_weight", None)
  if weight is None:
    return torch.ones(env.num_envs, device=env.device)
  return weight


def _ball_near(
  env: ManagerBasedRlEnv, cmd_speed: torch.Tensor, base: float, per_speed: float
) -> torch.Tensor:
  """Ball within ``base + per_speed * |v_cmd|`` of the robot, under a moving command."""
  dist = torch.norm(_ball_pos_b(env)[:, :2], dim=-1)
  return (dist < base + per_speed * cmd_speed) & (cmd_speed > 0.1)


def ball_in_zone(
  env: ManagerBasedRlEnv,
  zone: tuple[float, float] = (0.2, 0.0),
  std: float = 1.0,
  lateral_std: float | None = None,
) -> torch.Tensor:
  """exp(-dx^2 / std^2 - dy^2 / lateral_std^2): keep the ball just ahead of the feet.

  ``dx``, ``dy`` are the ball's offset from ``zone`` in the robot's yaw frame. A
  ``lateral_std`` below ``std`` makes sideways drift cost more than drift fore
  and aft (after MESSI's dribble reward); ``None`` keeps the isotropic kernel.
  """
  pos_b = _ball_pos_b(env)[:, :2]
  target = torch.tensor(zone, device=env.device)
  err = pos_b - target
  y_std = std if lateral_std is None else lateral_std
  scaled = err[:, 0].square() / std**2 + err[:, 1].square() / y_std**2
  env.extras["log"]["Metrics/ball_distance_mean"] = torch.mean(
    torch.norm(pos_b, dim=-1)
  )
  env.extras["log"]["Metrics/ball_lateral_offset_mean"] = torch.mean(pos_b[:, 1].abs())
  return torch.exp(-scaled)


def ball_velocity_match(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float = 1.0,
  near_base: float | None = None,
  near_per_speed: float = 0.25,
) -> torch.Tensor:
  """exp(-||v_ball,xy - v_cmd||^2 / std^2), optionally only while the ball is near.

  With ``near_base`` set, a ball that got away and rolls at the commanded
  velocity pays nothing, the same gate as ``ball_velocity_along_command``. A
  standing command (``|v_cmd| <= 0.1``) stays ungated: keeping the ball still
  is the task then, and that ball is not running away.
  """
  ball: Entity = env.scene["ball"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  err = ball.data.root_link_lin_vel_w[:, :2] - command[:, :2]
  match = torch.exp(-torch.sum(torch.square(err), dim=-1) / std**2)
  if near_base is not None:
    cmd_speed = torch.norm(command[:, :2], dim=-1)
    near = _ball_near(env, cmd_speed, near_base, near_per_speed)
    match = match * (near | (cmd_speed <= 0.1)).float()
  return _touch_weight(env, command_name) * match


def ball_velocity_along_command(
  env: ManagerBasedRlEnv,
  command_name: str,
  max_speed: float = 2.5,
  near_base: float = 0.4,
  near_per_speed: float = 0.25,
) -> torch.Tensor:
  """I_near * clip(v_ball . v_cmd_hat, 0, max) / max.

  Pays for ball speed along the commanded direction, but only while the ball
  is close to the robot, so booting it away and watching it roll pays nothing.
  """
  ball: Entity = env.scene["ball"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  cmd = command[:, :2]
  cmd_speed = torch.norm(cmd, dim=-1)
  cmd_dir = cmd / cmd_speed.clamp(min=1e-6).unsqueeze(-1)
  along = torch.sum(ball.data.root_link_lin_vel_w[:, :2] * cmd_dir, dim=-1)
  dist = torch.norm(_ball_pos_b(env)[:, :2], dim=-1)
  near = (dist < near_base + near_per_speed * cmd_speed) & (cmd_speed > 0.1)
  env.extras["log"]["Metrics/ball_speed_along_cmd_mean"] = torch.mean(along)
  env.extras["log"]["Metrics/ball_near_fraction"] = torch.mean(near.float())
  paid = near.float() * along.clamp(0.0, max_speed) / max_speed
  return _touch_weight(env, command_name) * paid


def face_ball(env: ManagerBasedRlEnv) -> torch.Tensor:
  """exp(-2 (1 - p_hat_x)), p_hat the unit base-to-ball vector in the yaw frame."""
  pos_b = _ball_pos_b(env)[:, :2]
  unit_x = pos_b[:, 0] / torch.norm(pos_b, dim=-1).clamp(min=1e-6)
  return torch.exp(-2.0 * (1.0 - unit_x))


def feet_too_close(
  env: ManagerBasedRlEnv,
  min_distance: float = 0.1,
  sharpness: float = 200.0,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """1 - exp(-k [d_min - ||p_L,xy - p_R,xy||]_+^2)."""
  asset: Entity = env.scene[asset_cfg.name]
  feet = asset.data.site_pos_w[:, asset_cfg.site_ids, :2]  # [B, 2, 2]
  dist = torch.norm(feet[:, 0] - feet[:, 1], dim=-1)
  shortfall = (min_distance - dist).clamp(min=0.0)
  return 1.0 - torch.exp(-sharpness * torch.square(shortfall))


def arm_posture(
  env: ManagerBasedRlEnv,
  deadband: float = 0.5,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Squared shoulder excursion from the default pose beyond a deadband.

  Not in JOGA. The pose reward averages over every joint and loosens with
  speed, so it lets the arms ride above the head when dribbling fast. Inside
  the deadband (rad) the arms are free to swing for balance.
  """
  robot: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  offset = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
  excess = (offset.abs() - deadband).clamp(min=0.0)
  return torch.sum(torch.square(excess), dim=-1)


def arm_posture_slow(
  env: ManagerBasedRlEnv,
  command_name: str,
  deadband: float = 0.3,
  slow_speed: float = 0.5,
  fast_speed: float = 1.0,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Squared arm-joint excursion beyond a deadband, at low commanded ball speed.

  Requested 2026-11-20: at low speed the arms should stay down, not come up
  for balance. Full strength up to ``slow_speed`` (including a standing
  command), fading out by ``fast_speed`` (m/s), above which the arms may swing.
  """
  robot: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  offset = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
  excess = (offset.abs() - deadband).clamp(min=0.0)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  speed = torch.norm(command[:, :2], dim=-1)
  slow = ((fast_speed - speed) / (fast_speed - slow_speed)).clamp(0.0, 1.0)
  return slow * torch.sum(torch.square(excess), dim=-1)


def sole_on_ball(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, str] = ("left_foot_ball_contact", "right_foot_ball_contact"),
  min_height: float = 0.04,
  max_xy: float = 0.08,
  force_threshold: float = 1.0,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """1 while a foot touches the top of the ball with its sole (a sole roll).

  A touch counts when that foot's ball contact sensor reads a force, its sole
  site is more than ``min_height`` above the ball's centre and within
  ``max_xy`` of it horizontally, i.e. the foot is on top of the ball rather
  than beside or behind it. ``asset_cfg.site_names`` are the two foot sites, in
  the same order as the sensors. Requested 2026-11-21, not in JOGA.
  """
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene["ball"]
  ball_pos = ball.data.root_link_pos_w
  feet = robot.data.site_pos_w[:, asset_cfg.site_ids]  # [B, 2, 3]
  on = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for i, name in enumerate(sensor_names):
    sensor = env.scene[name]
    assert sensor.data.force_history is not None
    force = torch.norm(sensor.data.force_history, dim=-1).flatten(1).max(dim=-1).values
    rel = feet[:, i] - ball_pos
    above = rel[:, 2] > min_height
    over = torch.norm(rel[:, :2], dim=-1) < max_xy
    on |= (force > force_threshold) & above & over
  return on.float()


def sole_near_ball_top(
  env: ManagerBasedRlEnv,
  std: float = 0.2,
  sole_offset: float = 0.018,
  ball_radius: float = 0.0785,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """exp(-d^2 / std^2), d from the nearer sole to the top of the ball.

  Shaping for ``sole_on_ball``: a robot that has only ever dribbled with the
  inside of its foot never lands a sole on the ball by chance. The sole is
  ``sole_offset`` below each foot site.
  """
  robot: Entity = env.scene[asset_cfg.name]
  ball: Entity = env.scene["ball"]
  top = ball.data.root_link_pos_w.clone()
  top[:, 2] += ball_radius
  soles = robot.data.site_pos_w[:, asset_cfg.site_ids].clone()  # [B, 2, 3]
  soles[..., 2] -= sole_offset
  d = torch.norm(soles - top[:, None], dim=-1).min(dim=-1).values
  return torch.exp(-torch.square(d) / std**2)


def joint_speed_excess(
  env: ManagerBasedRlEnv,
  max_speed: float = 5.0,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """Squared joint speed above ``max_speed`` (rad/s), summed over the joints.

  Free below the threshold, so the arms can still be used for balance; what
  it removes is the fast whip, which is the part that is dangerous on the
  real robot.
  """
  robot: Entity = env.scene[asset_cfg.name]
  speed = robot.data.joint_vel[:, asset_cfg.joint_ids].abs()
  peak = speed.max(dim=-1).values
  env.extras["log"]["Metrics/arm_peak_speed_mean"] = torch.mean(peak)
  return torch.sum(torch.square((speed - max_speed).clamp(min=0.0)), dim=-1)


def touch_cadence(
  env: ManagerBasedRlEnv,
  command_name: str,
  max_steps: float = 2.0,
  slow_speed: float = 0.6,
  fast_speed: float = 1.2,
  max_excess: float = 2.0,
  near_distance: float = 0.6,
) -> torch.Tensor:
  """Footsteps since the last foot touch beyond ``max_steps``, at low speed.

  Close control: when dribbling slowly the ball should be touched at least
  every second step. The penalty fades out between ``slow_speed`` and
  ``fast_speed`` (commanded, m/s), above which the robot may push the ball
  ahead and run after it. Not in JOGA.
  """
  term = env.command_manager.get_term(command_name)
  steps = getattr(term, "steps_since_touch", None)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  if steps is None:
    return torch.zeros(env.num_envs, device=env.device)
  speed = torch.norm(command[:, :2], dim=-1)
  slow = ((fast_speed - speed) / (fast_speed - slow_speed)).clamp(0.0, 1.0)
  moving = (speed > 0.1).float()
  # Capped, and only while the ball is at the robot's feet. Uncapped, the
  # count kept growing whenever the ball was not being touched and the policy
  # learned to end the episode instead.
  near = (torch.norm(_ball_pos_b(env)[:, :2], dim=-1) < near_distance).float()
  excess = (steps - max_steps).clamp(0.0, max_excess)
  return moving * near * slow * excess


def drive_ball_along_command(
  env: ManagerBasedRlEnv,
  command_name: str,
  near_base: float = 0.4,
  near_per_speed: float = 0.25,
) -> torch.Tensor:
  """Base velocity along the command, while the ball is near and lined up.

  Not in JOGA. A bridge out of the "stand beside the ball" optimum: the ball
  terms pay only once the ball is already moving, and a first tentative touch
  costs more (ball leaves the zone) than it earns. This pays the robot for
  walking in the commanded direction, scaled by how well the ball sits ahead
  of it in that direction, which is the state in which walking pushes the
  ball. Capped at the commanded speed, so it cannot pay for outrunning it.
  """
  robot: Entity = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  cmd = command[:, :2]
  cmd_speed = torch.norm(cmd, dim=-1)
  cmd_dir = cmd / cmd_speed.clamp(min=1e-6).unsqueeze(-1)
  ball: Entity = env.scene["ball"]
  rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
  dist = torch.norm(rel, dim=-1)
  alignment = torch.sum(rel / dist.clamp(min=1e-6).unsqueeze(-1) * cmd_dir, dim=-1)
  base_along = torch.sum(robot.data.root_link_lin_vel_w[:, :2] * cmd_dir, dim=-1)
  near = (dist < near_base + near_per_speed * cmd_speed) & (cmd_speed > 0.1)
  progress = torch.minimum(base_along.clamp(min=0.0), cmd_speed) / cmd_speed.clamp(
    min=1e-6
  )
  env.extras["log"]["Metrics/base_speed_along_cmd_mean"] = torch.mean(base_along)
  env.extras["log"]["Metrics/ball_alignment_mean"] = torch.mean(alignment)
  paid = near.float() * alignment.clamp(min=0.0) * progress
  return _touch_weight(env, command_name) * paid
