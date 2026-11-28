"""Receiving task rewards, after JOGA Table V (receive column).

Rewards that JOGA writes as one-off events (first touch, speed taken off the
ball) are divided by the step length here, so that their weight is the total
paid for the event rather than a rate that lasts one step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.dribbling.mdp.receive_command import ReceiveCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")


def _receive(env: ManagerBasedRlEnv, command_name: str) -> ReceiveCommand:
  return cast(ReceiveCommand, env.command_manager.get_term(command_name))


def _base_speed(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  robot: Entity = env.scene["robot"]
  vel = robot.data.root_link_vel_w
  return torch.norm(vel[:, :2], dim=-1), vel[:, 5].abs()


def ball_trapped(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_side I_zone exp(-4 ||v_ball||^2), reduced after a shin or knee touch."""
  rx = _receive(env, command_name)
  ball: Entity = env.scene["ball"]
  speed_sq = torch.sum(torch.square(ball.data.root_link_lin_vel_w), dim=-1)
  held = (rx.side & rx.in_zone).float() * torch.exp(-4.0 * speed_sq)
  return rx.touch_weight * held


def settle_progress(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """min(t_settle / T_settle, 1): how long the trap has held."""
  rx = _receive(env, command_name)
  return rx.touch_weight * rx.settle_fraction


def inside_first_touch(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """How far onto the inside of the foot the first touch was (0 to 1).

  Nothing if a shin or knee is on the ball during that touch.
  """
  rx = _receive(env, command_name)
  clean = rx.in_first_touch & ~rx.leg_touch
  return clean.float() * rx.first_medial / rx.cfg.first_touch_window_s


def touch_velocity_kill(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Speed (m/s) a foot touch takes off the ball; later touches count half."""
  rx = _receive(env, command_name)
  foot_touch = (~rx.leg_touch).float()
  return foot_touch * rx.speed_drop / env.step_dt


def approach_loose_ball(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_eng (1 - I_ctrl) exp(-2 d_foot): get a foot to a ball in play."""
  rx = _receive(env, command_name)
  loose = rx.engaged & ~rx.controlled
  return loose.float() * torch.exp(-2.0 * rx.foot_dist)


def stand_still_when_idle(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Stand still when no ball is in play, or when the ball is out of view."""
  rx = _receive(env, command_name)
  lin, yaw_rate = _base_speed(env)
  idle = (~rx.engaged).float() * torch.exp(-4.0 * torch.square(lin))
  blind = rx.blind.float() * torch.exp(-2.0 * lin - yaw_rate)
  return idle + blind


def pelvis_height(
  env: ManagerBasedRlEnv,
  min_height: float,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """[min_height - z_pelvis]+: do not crouch onto the ball."""
  robot: Entity = env.scene[asset_cfg.name]
  return (min_height - robot.data.root_link_pos_w[:, 2]).clamp(min=0.0)


def foot_on_ball(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Number of feet above the ball: do not step on it."""
  return _receive(env, command_name).feet_on_ball


def sole_contact(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
  """I_c (2 [toe up]+ + 4 sum_ankle-pitch [|q - q0| - 0.1]+): no sole traps."""
  rx = _receive(env, command_name)
  robot: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  offset = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
  ankle = torch.sum((offset.abs() - 0.1).clamp(min=0.0), dim=-1)
  return rx.touching.float() * (2.0 * rx.toe_up + 4.0 * ankle)


def move_when_blind(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_blind (||v||^2 + 0.25 w_z^2 + 0.5 ||q - q0||^2)."""
  rx = _receive(env, command_name)
  robot: Entity = env.scene["robot"]
  lin, yaw_rate = _base_speed(env)
  pose = torch.sum(
    torch.square(robot.data.joint_pos - robot.data.default_joint_pos), dim=-1
  )
  cost = torch.square(lin) + 0.25 * torch.square(yaw_rate) + 0.5 * pose
  return rx.blind.float() * cost


def joint_offset_l1(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
  """sum_j |q_j - q0_j| over the chosen joints (JOGA: arm deviation)."""
  robot: Entity = env.scene[asset_cfg.name]
  ids = asset_cfg.joint_ids
  offset = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
  return torch.sum(offset.abs(), dim=-1)


def redirect_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float = 0.5,
  loft_penalty: float = 0.2,
  relative_std: float = 0.0,
) -> torch.Tensor:
  """First touch: exp(-||v_ball,xy - v_cmd||^2 / std^2 - d_z v_z^2), scored
  in the window after the first foot touch; nothing for a shin or knee.

  With ``relative_std`` > 0 the tolerance is that fraction of the commanded
  speed (never above ``std``): a fixed 0.3 m/s is about 35 deg of direction at
  a 0.5 m/s command, so slow touches were barely asked to aim."""
  rx = _receive(env, command_name)
  ball: Entity = env.scene["ball"]
  vel = ball.data.root_link_lin_vel_w
  err = torch.sum(torch.square(vel[:, :2] - rx.command[:, :2]), dim=-1)
  loft = loft_penalty * torch.square(vel[:, 2])
  live = rx.in_redirect_window & ~rx.leg_touch
  if relative_std > 0.0:
    tol = (relative_std * torch.norm(rx.command[:, :2], dim=-1)).clamp(max=std)
    return live.float() * torch.exp(-err / tol.square().clamp(min=1e-4) - loft)
  return live.float() * torch.exp(-err / std**2 - loft)


def redirect_direction(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float = 0.2,
  min_speed_fraction: float = 0.5,
  start_s: float = 0.0,
) -> torch.Tensor:
  """First touch: exp(-angle^2 / std^2) for a ball leaving at a real share of
  the commanded speed. With ``start_s`` > 0, only from that long after the
  touch: where the ball ends up heading, not where it is while still turning."""
  rx = _receive(env, command_name)
  ball: Entity = env.scene["ball"]
  vel = ball.data.root_link_lin_vel_w[:, :2]
  cmd = rx.command[:, :2]
  speed, cmd_speed = torch.norm(vel, dim=-1), torch.norm(cmd, dim=-1)
  cos = torch.sum(vel * cmd, dim=-1) / (speed * cmd_speed).clamp(min=1e-6)
  angle = torch.acos(cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
  live = (
    rx.in_redirect_window & ~rx.leg_touch & (speed > min_speed_fraction * cmd_speed)
  )
  if start_s > 0.0:
    live &= rx.first_touch_steps >= int(round(start_s / env.step_dt))
  return live.float() * torch.exp(-torch.square(angle / std))


def follow_ball(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """After a controlling first touch: stay with the ball, ready to dribble."""
  rx = _receive(env, command_name)
  dist = torch.norm(rx.ball_pos_b[:, :2], dim=-1)
  return rx.after_redirect.float() * torch.exp(-2.0 * (dist - 0.3).clamp(min=0.0))


def stay_still_after_touch(
  env: ManagerBasedRlEnv, command_name: str, yaw_weight: float = 0.0
) -> torch.Tensor:
  """After a first-touch pass: stand still rather than chase the ball."""
  rx = _receive(env, command_name)
  lin, yaw_rate = _base_speed(env)
  # Turning counts too (2026-11-18): with walking speed alone the robot
  # pivoted on the spot after the pass and ended facing away from it.
  return rx.after_redirect.float() * torch.exp(-2.0 * lin - yaw_weight * yaw_rate)


def receive_pinch(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  allowance: float = 0.006,
) -> torch.Tensor:
  """Depth (cm) beyond ``allowance`` that the ball is squeezed into anything,
  deepest over the physics substeps, up to the end of the redirect window."""
  from mjlab.sensor import ContactSensor

  rx = _receive(env, command_name)
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.dist_history is not None
  deepest = (-sensor.data.dist_history).flatten(1).max(dim=-1).values
  depth = (deepest - allowance).clamp(min=0.0)
  active = ~rx.after_redirect
  return active.float() * 100.0 * depth


def spin_during_touch(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared yaw rate in the first-touch window: redirect the ball with the
  leg, not by pivoting the whole body."""
  rx = _receive(env, command_name)
  robot: Entity = env.scene["robot"]
  rate = robot.data.root_link_ang_vel_w[:, 2]
  return rx.in_redirect_window.float() * torch.square(rate)


def hold_heading_after_touch(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """After the first-touch window: keep facing the way the robot faced at the
  touch. Penalising the turn rate alone left a slow drift that cost almost
  nothing; the robot ended 70 deg round from where it received the ball."""
  rx = _receive(env, command_name)
  robot: Entity = env.scene["robot"]
  diff = robot.data.heading_w - rx.heading_at_touch
  angle = torch.atan2(torch.sin(diff), torch.cos(diff)).abs()
  return rx.after_redirect.float() * torch.exp(-2.0 * angle)
