"""Commanded ball velocity for the dribbling task.

Following JOGA (Appendix B.1), the operator commands where the *ball* should
go, as a planar world-frame velocity, and the policy decides how the body gets
it there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class BallVelocityCommand(CommandTerm):
  """World-frame planar ball velocity command, piecewise constant in time.

  The command tensor is ``[vx_w, vy_w, 0]``. The trailing zero keeps it
  shape-compatible with the velocity task's twist command, so the gait
  regularizers gated on ``|v_xy| + |w_z|`` work unchanged.
  """

  cfg: BallVelocityCommandCfg

  def __init__(self, cfg: BallVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.ball: Entity = env.scene[cfg.ball_name]
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.turn_rate = torch.zeros(self.num_envs, device=self.device)
    # True for the first command of an episode, which is aimed relative to
    # the robot's heading rather than uniformly over the circle.
    self._first = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    # True while the last thing to press on the ball was a shin or knee.
    self.leg_touch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.metrics["leg_touch"] = torch.zeros(self.num_envs, device=self.device)
    # Footsteps (foot touchdowns) taken since a foot last touched the ball.
    self.steps_since_touch = torch.zeros(self.num_envs, device=self.device)
    self._foot_down = torch.zeros(
      self.num_envs, 2, dtype=torch.bool, device=self.device
    )
    self.metrics["steps_per_touch"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_ball_vel"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["ball_speed_along_cmd"] = torch.zeros(
      self.num_envs, device=self.device
    )

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_w

  @property
  def touch_weight(self) -> torch.Tensor:
    """Scale for the ball rewards: reduced while the last touch was a leg."""
    return torch.where(self.leg_touch, self.cfg.leg_touch_scale, 1.0)

  def _sensor_force(self, name: str) -> torch.Tensor:
    """Peak contact force over the last control step, per environment."""
    sensor: ContactSensor = self._env.scene[name]
    assert sensor.data.force_history is not None
    force = torch.norm(sensor.data.force_history, dim=-1)  # [B, N, H]
    return force.flatten(1).max(dim=-1).values

  def _update_touch(self) -> None:
    cfg = self.cfg
    if cfg.dribble_leg_sensor is None or cfg.dribble_foot_sensors is None:
      return
    leg = self._sensor_force(cfg.dribble_leg_sensor) > cfg.touch_force_threshold
    foot = torch.zeros_like(leg)
    for name in cfg.dribble_foot_sensors:
      foot |= self._sensor_force(name) > cfg.touch_force_threshold
    # A foot touch clears the flag; a leg touch sets it, and wins a tie.
    self.leg_touch = torch.where(foot, torch.zeros_like(leg), self.leg_touch)
    self.leg_touch |= leg
    max_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    self.metrics["leg_touch"] += self.leg_touch.float() / max_step
    if cfg.ground_contact_sensor is not None:
      ground: ContactSensor = self._env.scene[cfg.ground_contact_sensor]
      assert ground.data.found is not None
      down = ground.data.found.reshape(self.num_envs, -1)[:, :2] > 0
      touchdowns = (down & ~self._foot_down).float().sum(dim=-1)
      self._foot_down = down
      self.steps_since_touch = torch.where(
        foot, torch.zeros_like(touchdowns), self.steps_since_touch + touchdowns
      )
      self.metrics["steps_per_touch"] = self.steps_since_touch

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    if env_ids is None:
      env_ids = slice(None)
    self._first[env_ids] = True
    self.leg_touch[env_ids] = False
    self.steps_since_touch[env_ids] = 0.0
    return super().reset(env_ids)

  def _update_metrics(self) -> None:
    self._update_touch()
    max_step = self.cfg.resampling_time_range[1] / self._env.step_dt
    ball_vel = self.ball.data.root_link_lin_vel_w[:, :2]
    cmd = self.vel_command_w[:, :2]
    self.metrics["error_ball_vel"] += torch.norm(cmd - ball_vel, dim=-1) / max_step
    cmd_dir = cmd / torch.norm(cmd, dim=-1, keepdim=True).clamp(min=1e-6)
    self.metrics["ball_speed_along_cmd"] += (
      torch.sum(ball_vel * cmd_dir, dim=-1) / max_step
    )

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    r = torch.empty(n, device=self.device)
    speed = r.uniform_(*self.cfg.speed_range).clone()
    # Subsequent commands: any world direction (sharp turns included).
    direction = r.uniform_(-math.pi, math.pi).clone()
    # First command of the episode: within a cone around the robot's heading,
    # so early training sees the ball roughly between robot and target.
    first = self._first[env_ids]
    # xquat is stale right after a reset (kinematics not yet forwarded), so
    # read the root orientation from qpos, which the reset event just wrote.
    data = self.robot.data
    quat = data.data.qpos[:, data.indexing.free_joint_q_adr[3:7]][env_ids]
    yaw = torch.atan2(
      2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
      1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
    )
    cone = r.uniform_(*self.cfg.initial_heading_range).clone()
    direction = torch.where(first, yaw + cone, direction)
    self._first[env_ids] = False

    standing = r.uniform_(0.0, 1.0) < self.cfg.rel_standing_envs
    speed = torch.where(standing, torch.zeros_like(speed), speed)

    self.vel_command_w[env_ids, 0] = speed * torch.cos(direction)
    self.vel_command_w[env_ids, 1] = speed * torch.sin(direction)
    self.vel_command_w[env_ids, 2] = 0.0

    # A share of commands also turn steadily, so the ball has to be carried
    # round a curve and not only redirected at each resample.
    turning = r.uniform_(0.0, 1.0) < self.cfg.rel_turning_envs
    rate = r.uniform_(*self.cfg.turn_rate_range).clone()
    tight = r.uniform_(0.0, 1.0) < self.cfg.rel_tight_turns
    radius = r.uniform_(*self.cfg.tight_radius_range).clone()
    tight_rate = (speed / radius).clamp(max=self.cfg.max_tight_turn_rate)
    side = torch.where(r.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
    rate = torch.where(tight, side * tight_rate, rate)

    # A share are fast and straight, roughly the way the robot faces: the
    # sprint with the ball that mixed commands rarely ask for.
    sprint = r.uniform_(0.0, 1.0) < self.cfg.rel_sprint_envs
    sprint &= ~first
    sprint_speed = r.uniform_(*self.cfg.sprint_speed_range).clone()
    cone = r.uniform_(-self.cfg.sprint_cone, self.cfg.sprint_cone).clone()
    sprint_dir = yaw + cone
    self.vel_command_w[env_ids, 0] = torch.where(
      sprint, sprint_speed * torch.cos(sprint_dir), self.vel_command_w[env_ids, 0]
    )
    self.vel_command_w[env_ids, 1] = torch.where(
      sprint, sprint_speed * torch.sin(sprint_dir), self.vel_command_w[env_ids, 1]
    )
    turning &= ~sprint
    self.turn_rate[env_ids] = torch.where(turning, rate, torch.zeros_like(rate))

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids
    # Rotate the command of the environments that were given a turn rate.
    angle = self.turn_rate * self._env.step_dt
    cos, sin = torch.cos(angle), torch.sin(angle)
    x, y = self.vel_command_w[:, 0].clone(), self.vel_command_w[:, 1].clone()
    self.vel_command_w[:, 0] = cos * x - sin * y
    self.vel_command_w[:, 1] = sin * x + cos * y

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    cmds = self.vel_command_w.cpu().numpy()
    ball_pos = self.ball.data.root_link_pos_w.cpu().numpy()
    ball_vel = self.ball.data.root_link_lin_vel_w.cpu().numpy()
    lift = np.array([0.0, 0.0, 0.25])
    for i in env_indices:
      if np.linalg.norm(ball_pos[i]) < 1e-6:
        continue
      start = ball_pos[i] + lift
      # Commanded ball velocity (green) and actual ball velocity (blue).
      visualizer.add_arrow(
        start,
        start + np.array([cmds[i, 0], cmds[i, 1], 0.0]) * self.cfg.viz_scale,
        color=(0.1, 0.8, 0.1, 0.8),
        width=0.02,
      )
      visualizer.add_arrow(
        start,
        start + np.array([ball_vel[i, 0], ball_vel[i, 1], 0.0]) * self.cfg.viz_scale,
        color=(0.1, 0.3, 0.9, 0.8),
        width=0.02,
      )
      if self.cfg.viz_path_s > 0.0:
        self._draw_path(visualizer, i, ball_pos[i], cmds[i])

  def _draw_path(self, visualizer: DebugVisualizer, i: int, pos, cmd) -> None:
    """Where the ball is being asked to go: the command integrated forward
    until the next resample (or ``viz_path_s``), as dots on the ground."""
    speed = float(np.hypot(cmd[0], cmd[1]))
    if speed < 0.05:
      return
    remaining = float(self.time_left[i].item()) if hasattr(self, "time_left") else 1e9
    horizon = min(self.cfg.viz_path_s, remaining)
    rate = float(self.turn_rate[i].item())
    heading = float(np.arctan2(cmd[1], cmd[0]))
    dt = 0.1
    x, y = float(pos[0]), float(pos[1])
    t = 0.0
    while t < horizon:
      x += speed * np.cos(heading) * dt
      y += speed * np.sin(heading) * dt
      heading += rate * dt
      t += dt
      fade = 1.0 - 0.6 * t / max(horizon, 1e-6)
      visualizer.add_sphere(
        center=np.array([x, y, 0.02]),
        radius=0.025,
        color=(1.0, 0.75, 0.0, fade),
      )


@dataclass(kw_only=True)
class BallVelocityCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  ball_name: str = "ball"
  speed_range: tuple[float, float] = (0.3, 1.0)
  """Commanded ball speed (m/s)."""
  initial_heading_range: tuple[float, float] = (-math.pi, math.pi)
  """Direction of the episode's first command, relative to the robot's yaw."""
  rel_standing_envs: float = 0.05
  """Fraction of commands that ask for the ball to be held still."""
  viz_path_s: float = 0.0
  """Draw the commanded ball path this many seconds ahead (0 = off)."""
  rel_sprint_envs: float = 0.0
  """Fraction of commands that are fast and straight, near the robot's heading."""
  sprint_speed_range: tuple[float, float] = (1.2, 1.8)
  sprint_cone: float = 0.5
  """Half-width (rad) of the sprint direction around the robot's heading."""
  rel_turning_envs: float = 0.0
  """Fraction of commands whose direction rotates at a steady rate."""
  turn_rate_range: tuple[float, float] = (0.0, 0.0)
  """Rotation rate (rad/s) of a turning command. Radius = speed / rate."""
  rel_tight_turns: float = 0.0
  """Fraction of turning commands given a tight radius from ``tight_radius_range``
  instead of a rate from ``turn_rate_range``. A uniform rate rarely asks for a
  radius under 0.6 m, and the K1 lost those turns when it changed gains."""
  tight_radius_range: tuple[float, float] = (0.3, 0.8)
  max_tight_turn_rate: float = 2.0
  """Cap (rad/s) on a tight turn's rate; the radius grows with speed above it."""
  viz_scale: float = 0.5
  dribble_leg_sensor: str | None = None
  """Contact sensor (with ``history_length``) for shin/knee on the ball. With
  ``dribble_foot_sensors``, turns on foot-only dribbling: the ball rewards are
  scaled by ``leg_touch_scale`` from a shin or knee touch until the next foot
  touch. Without it the K1 learned to shepherd the ball with its knees."""
  dribble_foot_sensors: tuple[str, str] | None = None
  ground_contact_sensor: str | None = None
  """Feet-on-ground contact sensor, to count footsteps between ball touches."""
  leg_touch_scale: float = 0.25
  touch_force_threshold: float = 1.0

  def build(self, env: ManagerBasedRlEnv) -> BallVelocityCommand:
    return BallVelocityCommand(self, env)
