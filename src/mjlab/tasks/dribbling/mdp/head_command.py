"""Head moved by something other than the policy, for the walk.

On the robot the head belongs to whatever needs it (looking for the ball,
tracking a teammate, a fixed gaze). The walk neither commands nor observes it,
so during training this term plays that outside controller: every few seconds
it picks a new head target (or the default gaze) and slews the head's position
target toward it at a limited speed, so the walk learns to keep its balance
whatever the head does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class HeadMotionCommand(CommandTerm):
  cfg: HeadMotionCommandCfg

  def __init__(self, cfg: HeadMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    ids, _ = self.robot.find_joints(
      (cfg.yaw_joint, cfg.pitch_joint), preserve_order=True
    )
    self.joint_ids = torch.tensor(ids, device=self.device)
    default = self.robot.data.default_joint_pos[:, self.joint_ids]
    self.default = default.clone()
    self.goal = default.clone()
    self.target = default.clone()
    self.metrics["head_offset"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    """The head's current position target (yaw, pitch)."""
    return self.target

  def _update_metrics(self) -> None:
    offset = (self.target - self.default).abs().sum(dim=-1)
    self.metrics["head_offset"] += offset * self._env.step_dt

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    r = torch.empty(n, device=self.device)
    yaw = r.uniform_(*self.cfg.yaw_range).clone()
    pitch = r.uniform_(*self.cfg.pitch_range).clone()
    goal = torch.stack([yaw, pitch], dim=-1)
    still = torch.rand(n, device=self.device) < self.cfg.rel_default_envs
    self.goal[env_ids] = torch.where(still[:, None], self.default[env_ids], goal)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    if env_ids is not None:
      # Reset: start at the default gaze.
      self.target[env_ids] = self.default[env_ids]
    else:
      step = self.cfg.max_speed * self._env.step_dt
      delta = (self.goal - self.target).clamp(-step, step)
      self.target += delta
    self.robot.set_joint_position_target(self.target, joint_ids=self.joint_ids)


@dataclass(kw_only=True)
class HeadMotionCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  yaw_joint: str = "AAHead_yaw"
  pitch_joint: str = "Head_pitch"
  yaw_range: tuple[float, float] = (-1.0, 1.0)
  """Head yaw targets (rad); the joint's range is +-1.0."""
  pitch_range: tuple[float, float] = (-0.2, 0.85)
  """Head pitch targets (rad), down positive; the joint's range is -0.35-0.855."""
  rel_default_envs: float = 0.3
  """Share of new targets that are just the default gaze."""
  max_speed: float = 3.0
  """Slew rate of the head's position target (rad/s), per joint."""

  def build(self, env: ManagerBasedRlEnv) -> HeadMotionCommand:
    return HeadMotionCommand(self, env)
