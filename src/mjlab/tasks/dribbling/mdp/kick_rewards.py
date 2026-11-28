"""Kicking task rewards, after JOGA Table V (passing / shooting column)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.sensor import ContactSensor
from mjlab.tasks.dribbling.mdp.kick_command import KickCommand
from mjlab.tasks.dribbling.mdp.rewards import _ball_pos_b

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _kick(env: ManagerBasedRlEnv, command_name: str) -> KickCommand:
  term = env.command_manager.get_term(command_name)
  assert isinstance(term, KickCommand)
  return term


def ball_exit_velocity(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float = 1.0,
  loft_penalty: float = 0.2,
  shot_speed: float | None = None,
  launch_angle_deg: float | None = None,
) -> torch.Tensor:
  """I_win exp(-||v_ball,xy - v_cmd||^2 / std^2 - d_z v_ball,z^2)."""
  kick = _kick(env, command_name)
  ball: Entity = env.scene["ball"]
  vel = ball.data.root_link_lin_vel_w
  err = torch.sum(torch.square(vel[:, :2] - kick.command[:, :2]), dim=-1)
  if launch_angle_deg is not None:
    # Air shot: the wanted velocity rises at this angle above the ground.
    vz_target = math.tan(math.radians(launch_angle_deg)) * torch.norm(
      kick.command[:, :2], dim=-1
    )
    err = err + torch.square(vel[:, 2] - vz_target)
    loft = torch.zeros_like(err)
  elif shot_speed is not None:
    # Full loft penalty for passes, none for shots at or above shot_speed.
    cmd_speed = torch.norm(kick.command[:, :2], dim=-1)
    pass_share = ((shot_speed - cmd_speed) / 1.0).clamp(0.0, 1.0)
    loft = pass_share * loft_penalty * torch.square(vel[:, 2])
  else:
    loft = loft_penalty * torch.square(vel[:, 2])
  return kick.window_weight * torch.exp(-err / std**2 - loft)


def ball_exit_direction(
  env: ManagerBasedRlEnv,
  command_name: str,
  std: float = 0.2,
  min_speed_fraction: float = 0.5,
) -> torch.Tensor:
  """I_win exp(-angle^2 / std^2) for a ball leaving at a real fraction of speed.

  Not in JOGA. Its exit-velocity kernel is 1 m/s wide, so at K1 pass speeds a
  ball 20 degrees off line still collects most of the reward; this term pays
  for the direction alone. The speed gate stops a slow roll on line counting.
  """
  kick = _kick(env, command_name)
  ball: Entity = env.scene["ball"]
  vel = ball.data.root_link_lin_vel_w[:, :2]
  cmd = kick.command[:, :2]
  speed = torch.norm(vel, dim=-1)
  cmd_speed = torch.norm(cmd, dim=-1)
  cos = torch.sum(vel * cmd, dim=-1) / (speed * cmd_speed).clamp(min=1e-6)
  angle = torch.acos(cos.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
  moving = speed > min_speed_fraction * cmd_speed
  return kick.window_weight * moving.float() * torch.exp(-torch.square(angle / std))


def ball_in_strike_zone(
  env: ManagerBasedRlEnv,
  command_name: str,
  zone: tuple[float, float] = (0.1, 0.0),
  sharpness: float = 6.0,
) -> torch.Tensor:
  """I_pre exp(-k ||p_ball,xy^b - zone||^2): get to the ball before the kick."""
  kick = _kick(env, command_name)
  pos_b = _ball_pos_b(env)[:, :2]
  target = torch.tensor(zone, device=env.device)
  dist_sq = torch.sum(torch.square(pos_b - target), dim=-1)
  return kick.pre_strike.float() * torch.exp(-sharpness * dist_sq)


def face_ball_before_kick(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_pre exp(-2 (1 - p_hat_x))."""
  kick = _kick(env, command_name)
  pos_b = _ball_pos_b(env)[:, :2]
  unit_x = pos_b[:, 0] / torch.norm(pos_b, dim=-1).clamp(min=1e-6)
  return kick.pre_strike.float() * torch.exp(-2.0 * (1.0 - unit_x))


def stay_still_after_kick(
  env: ManagerBasedRlEnv, command_name: str, yaw_weight: float = 0.0
) -> torch.Tensor:
  """(1 - I_pre) exp(-2 ||v_base,xy||): do not chase the ball after kicking it."""
  kick = _kick(env, command_name)
  robot: Entity = env.scene["robot"]
  speed = torch.norm(robot.data.root_link_lin_vel_w[:, :2], dim=-1)
  # Turning counts too (2026-11-18): with walking speed alone, spinning on
  # the spot after the strike cost nothing and the robot pivoted away.
  yaw_rate = robot.data.root_link_ang_vel_w[:, 2].abs() * yaw_weight
  return kick.struck.float() * torch.exp(-2.0 * speed - yaw_rate)


def time_to_kick(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """I_pre: a constant cost for every step the ball has not been struck."""
  return _kick(env, command_name).pre_strike.float()


def leg_ball_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 5.0,
) -> torch.Tensor:
  """Count leg geoms (shin, knee) pressing on the ball: kick with the foot."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  force = torch.norm(sensor.data.force, dim=-1)  # [B, N]
  return (force > force_threshold).sum(dim=-1).float()


def ball_pinch(
  env: ManagerBasedRlEnv,
  command_name: str,
  ball_radius: float,
  allowance: float = 0.003,
  sensor_name: str | None = None,
) -> torch.Tensor:
  """Depth (cm) the ball is pressed into the ground beyond ``allowance`` (m),
  up to the end of the strike window.

  Not in JOGA. The ball-ground contact is soft (JOGA's turf calibration), and
  a kick that stamps down on the ball squeezes it into the ground and it
  springs out far faster than the foot was moving: measured, 10 m/s from a
  3 m/s foot with the ball 15 mm into the ground. The real robot cannot rely
  on that.
  """
  kick = _kick(env, command_name)
  if sensor_name is not None:
    # Deepest ball contact over every physics substep of the last control
    # step: the squeeze lasts a few milliseconds and is gone by the time the
    # control step ends, so the ball's height at the step boundary misses it.
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.dist_history is not None
    deepest = (-sensor.data.dist_history).flatten(1).max(dim=-1).values
    depth = (deepest - allowance).clamp(min=0.0)
  else:
    ball: Entity = env.scene["ball"]
    height = ball.data.root_link_pos_w[:, 2]
    depth = (ball_radius - height - allowance).clamp(min=0.0)
  window_steps = int(round(kick.cfg.window_s / env.step_dt))
  active = ~kick.struck | (kick.steps_since_strike < window_steps)
  env.extras["log"]["Metrics/ball_pinch_mm"] = torch.mean(1000.0 * depth)
  return active.float() * 100.0 * depth


def spin_during_strike(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Squared yaw rate in the window after the strike: kick with the leg, not
  by pivoting the whole body."""
  kick = _kick(env, command_name)
  robot: Entity = env.scene["robot"]
  return kick.in_window.float() * torch.square(robot.data.root_link_ang_vel_w[:, 2])
