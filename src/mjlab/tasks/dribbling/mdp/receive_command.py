"""Zero ball-velocity command for the receiving task, with first-touch tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.dribbling.mdp.ball_command import (
  BallVelocityCommand,
  BallVelocityCommandCfg,
)
from mjlab.tasks.dribbling.mdp.observations import ball_visible_fraction
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


def _yaw(quat: torch.Tensor) -> torch.Tensor:
  return torch.atan2(
    2.0 * (quat[..., 0] * quat[..., 3] + quat[..., 1] * quat[..., 2]),
    1.0 - 2.0 * (quat[..., 2] ** 2 + quat[..., 3] ** 2),
  )


class ReceiveCommand(BallVelocityCommand):
  """Bring an incoming pass to rest in front of the robot (JOGA Table V).

  The command is zero ball velocity. This term owns the state the receive
  rewards are built from: which foot is on the ball and with which part of
  it, how many touches there have been, how long the ball has been trapped,
  and whether the camera has lost the ball.

  One departure from JOGA: its side-of-foot test accepts either side of the
  foot (``|u_y|``, and its headline receive is with the outside). Here only
  the inside of the foot counts, measured as the medial component of the
  unit foot-to-ball vector in the foot's yaw frame.
  """

  cfg: ReceiveCommandCfg

  def __init__(self, cfg: ReceiveCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self._site_ids, site_names = self.robot.find_sites(
      cfg.foot_site_names, preserve_order=True
    )
    assert list(site_names) == list(cfg.foot_site_names), site_names
    self._body_ids, body_names = self.robot.find_bodies(
      cfg.foot_body_names, preserve_order=True
    )
    assert list(body_names) == list(cfg.foot_body_names), body_names
    self._visible_params = dict(cfg.visible_params)
    camera_cfg = self._visible_params["camera_cfg"]
    assert isinstance(camera_cfg, SceneEntityCfg)
    camera_cfg.resolve(env.scene)

    def zeros(dtype: torch.dtype = torch.float) -> torch.Tensor:
      return torch.zeros(n, dtype=dtype, device=dev)

    self.touching = zeros(torch.bool)
    self.touch_count = zeros(torch.long)
    self.first_touch_steps = torch.full((n,), -1, device=dev)
    self.first_medial = zeros()
    self.medial = zeros()
    self.side = zeros(torch.bool)
    self.in_zone = zeros(torch.bool)
    self.settle_steps = zeros(torch.long)
    self.settled = zeros(torch.bool)
    self.blind_steps = zeros(torch.long)
    self.prev_speed = zeros()
    self.speed_drop = zeros()
    self.foot_dist = zeros()
    self.feet_on_ball = zeros()
    self.toe_up = zeros()
    self.ball_pos_b = torch.zeros(n, 3, device=dev)
    self.redirect_peak = zeros()
    self.heading_at_touch = zeros()
    for name in ("touched", "first_touch_inside", "side_touch", "trapped"):
      self.metrics[name] = zeros()
    if cfg.redirect_window_s > 0.0:
      self.metrics["redirect_speed_ratio"] = zeros()
      self.metrics["redirect_heading_error_deg"] = zeros()

  # State the rewards read.

  @property
  def engaged(self) -> torch.Tensor:
    """Ball in front of the robot and within reach of an approach."""
    dist = torch.norm(self.ball_pos_b[:, :2], dim=-1)
    return (self.ball_pos_b[:, 0] > 0.0) & (dist < self.cfg.engage_distance)

  @property
  def controlled(self) -> torch.Tensor:
    return (self.foot_dist < 0.3) & (self.prev_speed < 0.5)

  @property
  def blind(self) -> torch.Tensor:
    return self.blind_steps >= 2

  @property
  def in_first_touch(self) -> torch.Tensor:
    steps = int(round(self.cfg.first_touch_window_s / self._env.step_dt))
    return (self.first_touch_steps >= 0) & (self.first_touch_steps < steps)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if not self.cfg.redirect_from_passer:
      return
    # Aim relative to the direction the pass came from (back towards the
    # passer). The pass is launched by a reset event before this runs, so its
    # velocity is already in qvel even though the derived data is stale.
    data = self.ball.data
    vel = data.data.qvel[:, data.indexing.free_joint_v_adr[:2]][env_ids]
    back = torch.atan2(-vel[:, 1], -vel[:, 0])
    r = torch.empty(len(env_ids), device=self.device)
    direction = back + r.uniform_(*self.cfg.initial_heading_range)
    speed = torch.norm(self.vel_command_w[env_ids, :2], dim=-1)
    self.vel_command_w[env_ids, 0] = speed * torch.cos(direction)
    self.vel_command_w[env_ids, 1] = speed * torch.sin(direction)

  @property
  def in_redirect_window(self) -> torch.Tensor:
    """From the first foot touch until ``redirect_window_s`` after it."""
    steps = int(round(self.cfg.redirect_window_s / self._env.step_dt))
    return (self.first_touch_steps >= 0) & (self.first_touch_steps < steps)

  @property
  def after_redirect(self) -> torch.Tensor:
    steps = int(round(self.cfg.redirect_window_s / self._env.step_dt))
    return self.first_touch_steps >= steps

  def _update_redirect(self, speed: torch.Tensor) -> None:
    """Ball speed and heading error at its peak in the redirect window."""
    if self.cfg.redirect_window_s <= 0.0:
      return
    vel = self.ball.data.root_link_lin_vel_w[:, :2]
    planar = torch.norm(vel, dim=-1)
    cmd = self.vel_command_w[:, :2]
    cmd_speed = torch.norm(cmd, dim=-1).clamp(min=1e-6)
    peak = self.in_redirect_window & (planar > self.redirect_peak)
    self.redirect_peak = torch.where(peak, planar, self.redirect_peak)
    cos = torch.sum(vel * cmd, dim=-1) / (planar.clamp(min=1e-6) * cmd_speed)
    err = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    self.metrics["redirect_speed_ratio"] = self.redirect_peak / cmd_speed
    self.metrics["redirect_heading_error_deg"] = torch.where(
      peak, err, self.metrics["redirect_heading_error_deg"]
    )
    del speed

  @property
  def settle_fraction(self) -> torch.Tensor:
    held = self.settle_steps.float() * self._env.step_dt
    return (held / self.cfg.settle_time).clamp(max=1.0)

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    if env_ids is None:
      env_ids = slice(None)
    extras = super().reset(env_ids)
    for buf in (self.touching, self.side, self.in_zone, self.settled):
      buf[env_ids] = False
    for buf in (self.touch_count, self.settle_steps, self.blind_steps):
      buf[env_ids] = 0
    for buf in (self.first_medial, self.medial, self.speed_drop, self.prev_speed):
      buf[env_ids] = 0.0
    self.first_touch_steps[env_ids] = -1
    self.redirect_peak[env_ids] = 0.0
    # Unknown until the first update; start "far" so nothing fires at reset.
    self.foot_dist[env_ids] = 10.0
    self.feet_on_ball[env_ids] = 0.0
    self.toe_up[env_ids] = 0.0
    return extras

  def _update_metrics(self) -> None:
    cfg = self.cfg
    self._update_touch()
    self.metrics["leg_touch"] = self.leg_touch.float()

    robot, ball = self.robot.data, self.ball.data
    ball_pos = ball.root_link_pos_w
    speed = torch.norm(ball.root_link_lin_vel_w, dim=-1)
    self.ball_pos_b = quat_apply_inverse(
      yaw_quat(robot.root_link_quat_w), ball_pos - robot.root_link_pos_w
    )

    # Feet: which is on the ball, and where the ball sits in its frame.
    assert cfg.dribble_foot_sensors is not None
    force = torch.stack(
      [self._sensor_force(name) for name in cfg.dribble_foot_sensors], dim=-1
    )  # [B, 2]: left, right
    touching = force.max(dim=-1).values > cfg.touch_force_threshold
    foot = force.argmax(dim=-1)
    foot_pos = robot.site_pos_w[:, self._site_ids]  # [B, 2, 3]
    foot_quat = robot.body_link_quat_w[:, self._body_ids]  # [B, 2, 4]
    rel = ball_pos[:, None, :2] - foot_pos[..., :2]
    dist = torch.norm(rel, dim=-1)
    yaw = _yaw(foot_quat)
    unit = rel / dist.clamp(min=1e-6).unsqueeze(-1)
    lateral = -torch.sin(yaw) * unit[..., 0] + torch.cos(yaw) * unit[..., 1]
    # Medial is -y for the left foot and +y for the right.
    medial_both = torch.stack([-lateral[:, 0], lateral[:, 1]], dim=-1)
    rows = torch.arange(self.num_envs, device=self.device)
    medial = medial_both[rows, foot].clamp(0.0, 1.0)
    self.medial = torch.where(touching, medial, torch.zeros_like(medial))
    self.foot_dist = dist.min(dim=-1).values

    onset = touching & ~self.touching
    self.touch_count += onset.long()
    first = onset & (self.touch_count == 1)
    self.first_medial = torch.where(first, medial, self.first_medial)
    self.first_touch_steps = torch.where(
      self.first_touch_steps >= 0, self.first_touch_steps + 1, self.first_touch_steps
    )
    self.first_touch_steps = torch.where(
      first, torch.zeros_like(self.first_touch_steps), self.first_touch_steps
    )
    self.heading_at_touch = torch.where(
      first, self.robot.data.heading_w, self.heading_at_touch
    )
    self.side |= touching & (medial >= cfg.side_threshold)

    # Speed taken off the ball by this touch; later touches count half each.
    in_contact = touching | self.touching
    weight = torch.pow(2.0, 1.0 - self.touch_count.clamp(min=1).float())
    drop = (self.prev_speed - speed).clamp(min=0.0)
    self.speed_drop = torch.where(in_contact, weight * drop, torch.zeros_like(drop))
    self.prev_speed = speed
    self.touching = touching

    # Trap zone: near a point ahead of the robot, ahead of it, on the ground.
    zx, zy = cfg.zone
    offset = self.ball_pos_b[:, :2] - torch.tensor([zx, zy], device=self.device)
    on_ground = ball_pos[:, 2] < cfg.ball_radius + 0.03
    self.in_zone = (
      (torch.norm(offset, dim=-1) < cfg.zone_radius)
      & (self.ball_pos_b[:, 0] > 0.0)
      & on_ground
    )
    trapped = self.side & self.in_zone & (speed < cfg.trap_speed)
    self.settle_steps = torch.where(
      trapped, self.settle_steps + 1, torch.zeros_like(self.settle_steps)
    )
    self.settled |= self.settle_fraction >= 1.0

    visible = ball_visible_fraction(self._env, **self._visible_params) > 0.5
    self.blind_steps = torch.where(
      visible, torch.zeros_like(self.blind_steps), self.blind_steps + 1
    )

    # A foot above the ball (stepping on it), and the touching foot's toe
    # pointing up (a sole trap).
    above = (dist < cfg.ball_radius) & (foot_pos[..., 2] > 0.6 * cfg.ball_radius)
    self.feet_on_ball = above.float().sum(dim=-1)
    x_axis = quat_apply(
      foot_quat[rows, foot],
      torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3),
    )
    self.toe_up = torch.where(touching, x_axis[:, 2].clamp(min=0.0), 0.0)

    self._update_redirect(speed)

    self.metrics["touched"] = (self.touch_count > 0).float()
    self.metrics["first_touch_inside"] = self.first_medial
    self.metrics["side_touch"] = self.side.float()
    self.metrics["trapped"] = self.settled.float()


@dataclass(kw_only=True)
class ReceiveCommandCfg(BallVelocityCommandCfg):
  speed_range: tuple[float, float] = (0.0, 0.0)
  rel_standing_envs: float = 1.0
  ball_radius: float = 0.0785
  foot_site_names: tuple[str, str] = ("left_foot", "right_foot")
  foot_body_names: tuple[str, str] = ("left_foot_link", "right_foot_link")
  zone: tuple[float, float] = (0.18, 0.0)
  """Trap point (m) in the robot's yaw frame."""
  zone_radius: float = 0.18
  trap_speed: float = 0.3
  """The ball counts as trapped only below this speed (m/s)."""
  settle_time: float = 0.5
  """Seconds the trap must hold for the receive to count. Curriculum."""
  side_threshold: float = 0.0
  """Medial share of the foot-to-ball direction needed for an inside-of-foot
  touch (0 = any foot touch, 0.7 = clearly the inside). Curriculum."""
  first_touch_window_s: float = 0.2
  engage_distance: float = 3.0
  redirect_from_passer: bool = False
  """Measure the command's direction (``initial_heading_range``) from the
  direction the pass came from, rather than from the robot's heading."""
  redirect_window_s: float = 0.0
  """First-touch redirect: if > 0, the command is the ball velocity wanted
  straight off the first touch, and this is how long after the touch that
  velocity is scored."""
  visible_params: dict[str, Any] = field(default_factory=dict)
  """Arguments of ``ball_visible_fraction`` (camera body, offset, FOV)."""

  def build(self, env: ManagerBasedRlEnv) -> ReceiveCommand:
    return ReceiveCommand(self, env)
