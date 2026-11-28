"""Commanded ball exit velocity for the kicking task, with strike tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.tasks.dribbling.mdp.ball_command import (
  BallVelocityCommand,
  BallVelocityCommandCfg,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor


class KickCommand(BallVelocityCommand):
  """One commanded ball exit velocity per episode, plus the strike state.

  The kick rewards (JOGA Table V) are phased: ``I_pre`` before the strike,
  ``I_win`` for a short window after it, and "after" from the strike onward.
  This term owns that state. The strike is the first step the ball moves
  faster than ``strike_speed`` while within ``strike_radius`` of the robot;
  it latches for the rest of the episode, so a weak first touch is a spent
  kick rather than something to try again.

  A strike made with the shin or knee earns only ``leg_strike_scale`` of the
  window rewards: at full pay the policy learns to knee the ball, the easiest
  way to move it at speed; at zero it never finds out that moving the ball
  pays and stands beside it.

  Technique: a pass is struck with the inside of the foot, a toe punt is for
  power. The strike is scored by where the ball goes relative to the foot
  that hit it: along the foot's medial axis for an inside-foot kick, along
  its long axis for a toe punt. Below ``power_speed_range`` a toe punt keeps
  only ``toe_strike_scale`` of the window rewards; across that range the
  restriction fades out.
  """

  cfg: KickCommandCfg

  def __init__(self, cfg: KickCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.struck = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.steps_since_strike = torch.zeros(
      self.num_envs, dtype=torch.long, device=self.device
    )
    self.peak_speed = torch.zeros(self.num_envs, device=self.device)
    self.leg_strike = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    # Foot that last pressed on the ball (0 left, 1 right, -1 none) and the
    # technique score latched at the strike.
    self.last_foot = torch.full((self.num_envs,), -1, device=self.device)
    self.inside_score = torch.zeros(self.num_envs, device=self.device)
    self.technique = torch.ones(self.num_envs, device=self.device)
    self._foot_body_ids: list[int] | None = None
    if cfg.foot_contact_sensors is not None:
      ids, names = self.robot.find_bodies(cfg.foot_body_names, preserve_order=True)
      assert list(names) == list(cfg.foot_body_names), names
      self._foot_body_ids = ids
    self.metrics["inside_foot"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["leg_strike"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["struck"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["peak_speed_ratio"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["peak_heading_error_deg"] = torch.zeros(
      self.num_envs, device=self.device
    )

  @property
  def pre_strike(self) -> torch.Tensor:
    return ~self.struck

  @property
  def in_window(self) -> torch.Tensor:
    window_steps = int(round(self.cfg.window_s / self._env.step_dt))
    return self.struck & (self.steps_since_strike < window_steps)

  @property
  def window_weight(self) -> torch.Tensor:
    """1 inside the reward window, scaled down for a leg kick or a toe punt."""
    scale = torch.where(self.leg_strike, self.cfg.leg_strike_scale, self.technique)
    return self.in_window.float() * scale

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    cfg = self.cfg
    if cfg.power_fraction <= 0.0:
      return
    # A share of kicks are power shots: forward cone, higher speeds.
    n = len(env_ids)
    r = torch.empty(n, device=self.device)
    power = r.uniform_(0.0, 1.0).clone() < cfg.power_fraction
    speed = r.uniform_(*cfg.power_speed_range).clone()
    cone = r.uniform_(*cfg.power_heading_range).clone()
    data = self.robot.data
    quat = data.data.qpos[:, data.indexing.free_joint_q_adr[3:7]][env_ids]
    yaw = torch.atan2(
      2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
      1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
    )
    direction = yaw + cone
    vx = torch.where(
      power, speed * torch.cos(direction), self.vel_command_w[env_ids, 0]
    )
    vy = torch.where(
      power, speed * torch.sin(direction), self.vel_command_w[env_ids, 1]
    )
    self.vel_command_w[env_ids, 0] = vx
    self.vel_command_w[env_ids, 1] = vy

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    if env_ids is None:
      env_ids = slice(None)
    extras = super().reset(env_ids)
    self.struck[env_ids] = False
    self.steps_since_strike[env_ids] = 0
    self.peak_speed[env_ids] = 0.0
    self.leg_strike[env_ids] = False
    self.last_foot[env_ids] = -1
    self.inside_score[env_ids] = 0.0
    self.technique[env_ids] = 1.0
    return extras

  def _update_metrics(self) -> None:
    ball_vel = self.ball.data.root_link_lin_vel_w[:, :2]
    speed = torch.norm(ball_vel, dim=-1)
    rel = self.ball.data.root_link_pos_w[:, :2] - self.robot.data.root_link_pos_w[:, :2]
    near = torch.norm(rel, dim=-1) < self.cfg.strike_radius
    cmd_speed_now = torch.norm(self.vel_command_w[:, :2], dim=-1)
    threshold = (self.cfg.strike_speed_fraction * cmd_speed_now).clamp(
      min=self.cfg.strike_speed
    )
    new_strike = ~self.struck & near & (speed > threshold)
    self.steps_since_strike = torch.where(
      self.struck, self.steps_since_strike + 1, self.steps_since_strike
    )
    self.struck |= new_strike
    if self.cfg.foot_contact_sensors is not None:
      self._update_technique(new_strike, ball_vel, speed)
    if self.cfg.leg_contact_sensor is not None:
      # Any leg contact up to the end of the window spoils the kick. The
      # substep history catches a contact that ends between control steps.
      sensor: ContactSensor = self._env.scene[self.cfg.leg_contact_sensor]
      assert sensor.data.force_history is not None
      force = torch.norm(sensor.data.force_history, dim=-1)  # [B, N, H]
      leg_hit = force.flatten(1).max(dim=-1).values > self.cfg.leg_force_threshold
      window_steps = int(round(self.cfg.window_s / self._env.step_dt))
      open_ = ~self.struck | (self.steps_since_strike < window_steps)
      self.leg_strike |= leg_hit & open_
    self.metrics["leg_strike"] = self.leg_strike.float()

    cmd = self.vel_command_w[:, :2]
    cmd_speed = torch.norm(cmd, dim=-1).clamp(min=1e-6)
    # Speed and heading error at the ball's peak speed (JOGA Sec. III-C).
    is_peak = self.struck & (speed > self.peak_speed)
    self.peak_speed = torch.where(is_peak, speed, self.peak_speed)
    cos = torch.sum(ball_vel * cmd, dim=-1) / (speed.clamp(min=1e-6) * cmd_speed)
    heading_err = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    self.metrics["struck"] = self.struck.float()
    self.metrics["peak_speed_ratio"] = self.peak_speed / cmd_speed
    self.metrics["peak_heading_error_deg"] = torch.where(
      is_peak, heading_err, self.metrics["peak_heading_error_deg"]
    )

  def _update_technique(
    self, new_strike: torch.Tensor, ball_vel: torch.Tensor, speed: torch.Tensor
  ) -> None:
    cfg = self.cfg
    assert cfg.foot_contact_sensors is not None
    assert self._foot_body_ids is not None
    forces = []
    for name in cfg.foot_contact_sensors:
      sensor: ContactSensor = self._env.scene[name]
      assert sensor.data.force_history is not None
      force = torch.norm(sensor.data.force_history, dim=-1)  # [B, N, H]
      forces.append(force.flatten(1).max(dim=-1).values)
    force = torch.stack(forces, dim=-1)  # [B, 2]: left, right
    touched = force.max(dim=-1).values > cfg.foot_force_threshold
    self.last_foot = torch.where(touched, force.argmax(dim=-1), self.last_foot)

    # Ball direction in the striking foot's yaw frame. The foot's medial axis
    # is -y for the left foot and +y for the right.
    foot = self.last_foot.clamp(min=0)
    quat = self.robot.data.body_link_quat_w[:, self._foot_body_ids]  # [B, 2, 4]
    quat = quat[torch.arange(self.num_envs, device=self.device), foot]
    yaw = torch.atan2(
      2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
      1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
    )
    direction = ball_vel / speed.clamp(min=1e-6).unsqueeze(-1)
    lateral = -torch.sin(yaw) * direction[:, 0] + torch.cos(yaw) * direction[:, 1]
    medial = torch.where(foot == 0, -lateral, lateral)
    inside = (medial / cfg.inside_full).clamp(0.0, 1.0)
    inside = torch.where(self.last_foot >= 0, inside, torch.zeros_like(inside))

    lo, hi = cfg.power_speed_range
    cmd_speed = torch.norm(self.vel_command_w[:, :2], dim=-1)
    power = ((cmd_speed - lo) / (hi - lo)).clamp(0.0, 1.0)
    allowed = torch.maximum(inside, power)
    technique = cfg.toe_strike_scale + (1.0 - cfg.toe_strike_scale) * allowed
    self.inside_score = torch.where(new_strike, inside, self.inside_score)
    self.technique = torch.where(new_strike, technique, self.technique)
    self.metrics["inside_foot"] = self.inside_score


@dataclass(kw_only=True)
class KickCommandCfg(BallVelocityCommandCfg):
  strike_speed: float = 0.5
  """Ball speed (m/s) above which the ball counts as struck."""
  strike_speed_fraction: float = 0.0
  """If set, the ball must also exceed this share of the commanded speed.
  For kicks out of a dribble, where the ball is already rolling and a
  dribbling touch must not count as the kick."""
  strike_radius: float = 0.6
  """The ball must be this close (m) to the robot for a strike to register."""
  window_s: float = 0.4
  """Length of the post-strike window in which exit velocity is rewarded."""
  leg_contact_sensor: str | None = None
  """Contact sensor (with ``history_length`` set) for shin/knee on the ball."""
  leg_strike_scale: float = 0.25
  """Share of the window rewards kept by a kick made with the leg."""
  leg_force_threshold: float = 5.0
  """Leg-ball force (N) above which the kick counts as made with the leg."""

  foot_contact_sensors: tuple[str, str] | None = None
  """Foot-ball contact sensors (left, right), each with ``history_length``.
  Setting this turns on the inside-of-foot technique scoring."""
  foot_body_names: tuple[str, str] = ("left_foot_link", "right_foot_link")
  foot_force_threshold: float = 1.0
  """Foot-ball force (N) above which the foot counts as touching the ball."""
  inside_full: float = 0.87
  """Medial share of the ball's direction (sine of the angle between the
  foot's long axis and the ball's path) at which the kick counts fully as
  inside-of-foot: 0.87 is the foot turned 60 degrees to the ball's path."""
  toe_strike_scale: float = 0.25
  """Share of the window rewards kept by a toe punt at pass speed."""
  power_speed_range: tuple[float, float] = (3.5, 4.5)
  """Commanded speed (m/s) over which the toe punt goes from penalised to
  free."""

  power_fraction: float = 0.0
  """Share of kicks that are power shots (forward cone, higher speeds)."""
  power_speed_range: tuple[float, float] = (5.0, 8.0)
  power_heading_range: tuple[float, float] = (-0.785, 0.785)

  def build(self, env: ManagerBasedRlEnv) -> KickCommand:
    return KickCommand(self, env)
