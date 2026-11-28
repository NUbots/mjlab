"""Dribbling observations: ball command, and the ball as a head camera sees it."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_CFG = SceneEntityCfg("robot")
_BALL_CFG = SceneEntityCfg("ball")


def ball_command_b(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """Commanded planar ball velocity, expressed in the robot's yaw frame.

  JOGA feeds the world-frame command plus the world-frame heading; rotating
  the command by the heading carries the same information in two numbers and
  needs no absolute heading on the robot beyond what makes the command.
  """
  robot: Entity = env.scene["robot"]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  cmd_b = quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), command)
  return cmd_b[:, :2]


def ball_pos_yaw_frame(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  """Privileged: true ball position relative to the base, in its yaw frame."""
  robot: Entity = env.scene[robot_cfg.name]
  ball: Entity = env.scene[ball_cfg.name]
  rel_w = ball.data.root_link_pos_w - robot.data.root_link_pos_w
  return quat_apply_inverse(yaw_quat(robot.data.root_link_quat_w), rel_w)


def ball_vel_yaw_frame(
  env: ManagerBasedRlEnv,
  robot_cfg: SceneEntityCfg = _ROBOT_CFG,
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> torch.Tensor:
  """Privileged: true ball linear velocity, in the base's yaw frame."""
  robot: Entity = env.scene[robot_cfg.name]
  ball: Entity = env.scene[ball_cfg.name]
  return quat_apply_inverse(
    yaw_quat(robot.data.root_link_quat_w), ball.data.root_link_lin_vel_w
  )


def ball_in_camera_frame(
  env: ManagerBasedRlEnv,
  camera_cfg: SceneEntityCfg,
  camera_offset: tuple[float, float, float],
  ball_cfg: SceneEntityCfg = _BALL_CFG,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Ball position in the head camera frame (x forward, y left, z up)."""
  robot: Entity = env.scene[camera_cfg.name]
  ball: Entity = env.scene[ball_cfg.name]
  head_pos = robot.data.body_link_pos_w[:, camera_cfg.body_ids, :].squeeze(1)
  head_quat = robot.data.body_link_quat_w[:, camera_cfg.body_ids, :].squeeze(1)
  offset = torch.tensor(camera_offset, device=env.device).expand_as(head_pos)
  cam_pos = head_pos + quat_apply(head_quat, offset)
  pos_c = quat_apply_inverse(head_quat, ball.data.root_link_pos_w - cam_pos)
  return pos_c, head_quat


class ball_camera_observation:
  """Ball as the onboard head camera reports it: ``(x, y, z, visible)``.

  Mirrors JOGA's ball observation (Appendix B.1): position in the camera
  frame with a binary visibility flag; when the ball is outside the field of
  view, beyond detection range, or dropped by the detector, the last
  observation is held. Because the camera rides on the actuated head, the
  policy has to learn where to look.

  JOGA samples detection error from a model fitted to hardware data (PAM).
  Without that data this uses the range-proportional Gaussian baseline: the
  error grows with distance, as monocular range from box size does.
  """

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    self._last = torch.zeros(env.num_envs, 4, device=env.device)
    # A plausible "ball just ahead on the ground" prior until first seen.
    self._prior = torch.tensor([0.5, 0.0, -0.8, 0.0], device=env.device)
    self._last[:] = self._prior

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._last[env_ids] = self._prior

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    camera_cfg: SceneEntityCfg,
    camera_offset: tuple[float, float, float] = (0.06, 0.0, 0.07),
    hfov_deg: float = 90.0,
    vfov_deg: float = 60.0,
    max_range: float = 5.0,
    corrupt: bool = False,
    noise_std_base: float = 0.01,
    noise_std_per_m: float = 0.03,
    dropout_prob: float = 0.03,
    ball_cfg: SceneEntityCfg = _BALL_CFG,
  ) -> torch.Tensor:
    pos_c, _ = ball_in_camera_frame(env, camera_cfg, camera_offset, ball_cfg)
    dist = torch.norm(pos_c, dim=-1)
    azimuth = torch.atan2(pos_c[:, 1], pos_c[:, 0])
    elevation = torch.atan2(pos_c[:, 2], pos_c[:, 0].clamp(min=1e-6))
    visible = (
      (pos_c[:, 0] > 0.0)
      & (azimuth.abs() < math.radians(hfov_deg) / 2.0)
      & (elevation.abs() < math.radians(vfov_deg) / 2.0)
      & (dist < max_range)
    )
    if corrupt:
      std = (noise_std_base + noise_std_per_m * dist).unsqueeze(-1)
      pos_c = pos_c + torch.randn_like(pos_c) * std
      visible &= torch.rand_like(dist) > dropout_prob
    fresh = torch.cat([pos_c, torch.ones_like(dist).unsqueeze(-1)], dim=-1)
    held = self._last.clone()
    held[:, 3] = 0.0
    self._last = torch.where(visible.unsqueeze(-1), fresh, held)
    return self._last.clone()


def _interp(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
  """np.interp for a 1-D tensor of query points (clamped at the ends)."""
  idx = torch.searchsorted(xp, x.clamp(xp[0], xp[-1]), right=True).clamp(1, len(xp) - 1)
  x0, x1, f0, f1 = xp[idx - 1], xp[idx], fp[idx - 1], fp[idx]
  w = ((x - x0) / (x1 - x0).clamp(min=1e-9)).clamp(0.0, 1.0)
  return f0 + w * (f1 - f0)


def _in_view(
  pos_c: torch.Tensor, hfov_deg: float, vfov_deg: float, max_range: float
) -> torch.Tensor:
  dist = torch.norm(pos_c, dim=-1)
  azimuth = torch.atan2(pos_c[:, 1], pos_c[:, 0])
  elevation = torch.atan2(pos_c[:, 2], pos_c[:, 0].clamp(min=1e-6))
  return (
    (pos_c[:, 0] > 0.0)
    & (azimuth.abs() < math.radians(hfov_deg) / 2.0)
    & (elevation.abs() < math.radians(vfov_deg) / 2.0)
    & (dist < max_range)
  )


class ball_camera_yolo_observation:
  """The ball as NUbots' skill::Walk builds it from Yolo detections.

  Same ``(x, y, z, visible)`` as :class:`ball_camera_observation`, but with
  the timing of the real pipeline, measured on the K1 (2026-11-27) and in
  NUSim with Yolo:

  - Images are taken every ``period_steps`` policy steps (12-25 Hz), and each
    detection reaches the policy ``latency_steps`` later (60-180 ms).
  - A detection is a world-frame point taken when its image was, with
    range-proportional noise and a per-episode bias (ray-to-ground errors).
    Each step the newest detection that has arrived is moved into the camera
    frame of now, as skill::Walk does, and counts as seen only if it is at
    most ``max_age_s`` old and inside the field of view now.
  - Detections are missed at random, more often near the image's edges (the
    ball at the feet sits at the bottom of the image), and in blind spells of
    up to a couple of seconds.
  - Otherwise the last sighting is held with the flag down.

  The ranges are sampled per episode, so the policy sees the robot's slow,
  late pipeline and NUSim's faster one.
  """

  BUF = 16

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    p = cfg.params
    self._latency_rng = p.get("latency_steps", (3, 9))
    self._period_rng = p.get("period_steps", (2, 4))
    self._miss_rng = p.get("miss_prob", (0.03, 0.2))
    self._bias_std = p.get("bias_std", 0.02)
    self._dt = env.step_dt
    self._buf_pos = torch.zeros(n, self.BUF, 3, device=dev)
    self._buf_det = torch.zeros(n, self.BUF, dtype=torch.bool, device=dev)
    self._step = torch.zeros(n, dtype=torch.long, device=dev)
    self._latency = torch.zeros(n, dtype=torch.long, device=dev)
    self._period = torch.ones(n, dtype=torch.long, device=dev)
    self._phase = torch.zeros(n, dtype=torch.long, device=dev)
    self._miss = torch.zeros(n, device=dev)
    self._bias = torch.zeros(n, 3, device=dev)
    self._blind_left = torch.zeros(n, dtype=torch.long, device=dev)
    self._prior = torch.tensor([0.5, 0.0, -0.8, 0.0], device=dev)
    self._last = self._prior.expand(n, 4).clone()
    self.reset(None)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    n = self._step[env_ids].shape[0]
    dev = self._step.device
    self._buf_det[env_ids] = False
    self._step[env_ids] = 0
    lo, hi = self._latency_rng
    self._latency[env_ids] = torch.randint(lo, hi + 1, (n,), device=dev)
    lo, hi = self._period_rng
    period = torch.randint(lo, hi + 1, (n,), device=dev)
    self._period[env_ids] = period
    self._phase[env_ids] = (torch.rand(n, device=dev) * period).long()
    lo, hi = self._miss_rng
    self._miss[env_ids] = lo + (hi - lo) * torch.rand(n, device=dev)
    bias = torch.randn(n, 3, device=dev) * self._bias_std
    bias[:, 2] *= 0.5
    self._bias[env_ids] = bias
    self._blind_left[env_ids] = 0
    self._last[env_ids] = self._prior

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    camera_cfg: SceneEntityCfg,
    camera_offset: tuple[float, float, float] = (0.06, 0.0, 0.07),
    hfov_deg: float = 90.0,
    vfov_deg: float = 60.0,
    max_range: float = 9.0,
    corrupt: bool = True,
    latency_steps: tuple[int, int] = (3, 9),
    period_steps: tuple[int, int] = (2, 4),
    miss_prob: tuple[float, float] = (0.03, 0.2),
    edge_deg: float = 10.0,
    edge_miss_prob: float = 0.5,
    blind_rate_hz: float = 0.15,
    blind_s: tuple[float, float] = (0.2, 2.0),
    bias_std: float = 0.02,
    noise_std_base: float = 0.015,
    noise_std_per_m: float = 0.03,
    max_age_s: float = 0.3,
    range_detect: tuple[tuple[float, float], ...] | None = None,
    ball_cfg: SceneEntityCfg = _BALL_CFG,
  ) -> torch.Tensor:
    del corrupt, latency_steps, period_steps, miss_prob, bias_std  # see __init__
    robot: Entity = env.scene[camera_cfg.name]
    ball: Entity = env.scene[ball_cfg.name]
    head_pos = robot.data.body_link_pos_w[:, camera_cfg.body_ids, :].squeeze(1)
    head_quat = robot.data.body_link_quat_w[:, camera_cfg.body_ids, :].squeeze(1)
    offset = torch.tensor(camera_offset, device=env.device).expand_as(head_pos)
    cam_pos = head_pos + quat_apply(head_quat, offset)
    ball_w = ball.data.root_link_pos_w
    pos_c = quat_apply_inverse(head_quat, ball_w - cam_pos)
    n, dev = pos_c.shape[0], pos_c.device

    # Blind spells: the detector loses the ball for a while.
    starting = (self._blind_left == 0) & (
      torch.rand(n, device=dev) < blind_rate_hz * self._dt
    )
    spell = torch.empty(n, device=dev).uniform_(*blind_s) / self._dt
    self._blind_left = torch.where(
      starting, spell.long(), (self._blind_left - 1).clamp(min=0)
    )

    # This step's image, if one is taken, and whether Yolo finds the ball in it.
    capture = (self._step + self._phase) % self._period == 0
    azimuth = torch.atan2(pos_c[:, 1], pos_c[:, 0])
    elevation = torch.atan2(pos_c[:, 2], pos_c[:, 0].clamp(min=1e-6))
    edge = (elevation < -(math.radians(vfov_deg) / 2 - math.radians(edge_deg))) | (
      azimuth.abs() > math.radians(hfov_deg) / 2 - math.radians(edge_deg)
    )
    dist = torch.norm(pos_c, dim=-1, keepdim=True)
    if range_detect is not None:
      # Detection probability against range, linear between (range, probability)
      # knots, as measured for NUSim's Yolo (scripts/dribbling/pam).
      knots = torch.tensor(range_detect, device=dev)
      p_det = _interp(dist.squeeze(-1), knots[:, 0], knots[:, 1])
      capture = capture & (torch.rand(n, device=dev) < p_det)
    detected = (
      capture
      & _in_view(pos_c, hfov_deg, vfov_deg, max_range)
      & (torch.rand(n, device=dev) > self._miss)
      & ~(edge & (torch.rand(n, device=dev) < edge_miss_prob))
      & (self._blind_left == 0)
    )
    noise = torch.randn(n, 3, device=dev) * (noise_std_base + noise_std_per_m * dist)
    slot = self._step % self.BUF
    rows = torch.arange(n, device=dev)
    self._buf_pos[rows, slot] = ball_w + self._bias + noise
    self._buf_det[rows, slot] = detected

    # The newest detection that has arrived (lag >= latency) and is fresh.
    lags = torch.arange(self.BUF, device=dev)
    idx = (self._step.unsqueeze(1) - lags.unsqueeze(0)) % self.BUF
    det = torch.gather(self._buf_det, 1, idx)
    max_lag = int(max_age_s / self._dt + 1e-6)
    ok = (
      det
      & (lags.unsqueeze(0) >= self._latency.unsqueeze(1))
      & (lags.unsqueeze(0) <= self._step.unsqueeze(1))
      & (lags.unsqueeze(0) <= max_lag)
    )
    has = ok.any(dim=1)
    first = torch.argmax(ok.int(), dim=1)
    chosen = self._buf_pos[rows, idx[rows, first]]
    seen_c = quat_apply_inverse(head_quat, chosen - cam_pos)
    seen = has & _in_view(seen_c, hfov_deg, vfov_deg, max_range)

    fresh = torch.cat([seen_c, torch.ones(n, 1, device=dev)], dim=-1)
    held = self._last.clone()
    held[:, 3] = 0.0
    self._last = torch.where(seen.unsqueeze(-1), fresh, held)
    self._step += 1
    return self._last.clone()


def ball_visible_fraction(
  env: ManagerBasedRlEnv,
  camera_cfg: SceneEntityCfg,
  camera_offset: tuple[float, float, float] = (0.06, 0.0, 0.07),
  hfov_deg: float = 90.0,
  vfov_deg: float = 60.0,
  max_range: float = 5.0,
) -> torch.Tensor:
  """Metric: 1 where the (noise-free) ball is inside the camera's view."""
  pos_c, _ = ball_in_camera_frame(env, camera_cfg, camera_offset)
  dist = torch.norm(pos_c, dim=-1)
  azimuth = torch.atan2(pos_c[:, 1], pos_c[:, 0])
  elevation = torch.atan2(pos_c[:, 2], pos_c[:, 0].clamp(min=1e-6))
  visible = (
    (pos_c[:, 0] > 0.0)
    & (azimuth.abs() < math.radians(hfov_deg) / 2.0)
    & (elevation.abs() < math.radians(vfov_deg) / 2.0)
    & (dist < max_range)
  )
  return visible.float()
