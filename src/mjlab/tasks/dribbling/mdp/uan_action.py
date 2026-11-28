"""Joint position actions corrected by a learned whole-body actuator network.

After JOGA's WB-UAN: a network fitted to recorded motion (NUSim or hardware) by
scripts/dribbling/dyn/fit_uan.py adds a correction to every joint target, so the
simulated motion follows the recorded system's. It sees the last three policy
steps of joint positions, joint velocities, the uncorrected targets, base
angular velocity and projected gravity, scaled as in the fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["UanJointPositionAction", "UanJointPositionActionCfg"]


@dataclass(kw_only=True)
class UanJointPositionActionCfg(JointPositionActionCfg):
  """Joint position targets plus the correction of a TorchScript network."""

  uan_path: str
  """TorchScript network from scripts/dribbling/dyn/export_uan.py."""
  uan_scale: float = 0.1
  """Radians of correction per unit of network output, as in the fit."""
  uan_clip: float = 3.0
  history: int = 3

  def build(self, env: ManagerBasedRlEnv) -> UanJointPositionAction:
    return UanJointPositionAction(self, env)


class UanJointPositionAction(JointPositionAction):
  """``JointPositionAction`` whose targets the actuator network corrects."""

  cfg: UanJointPositionActionCfg

  def __init__(self, cfg: UanJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._uan = torch.jit.load(cfg.uan_path, map_location=self.device).eval()
    n_joints = self._num_targets
    self._frame_dim = 3 * n_joints + 6
    self._hist = torch.zeros(
      self.num_envs, cfg.history, self._frame_dim, device=self.device
    )
    self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
    self.correction = torch.zeros(self.num_envs, n_joints, device=self.device)

  def _frame(self, target: torch.Tensor) -> torch.Tensor:
    data = self._entity.data
    ids = self._target_ids
    return torch.cat(
      [
        data.joint_pos[:, ids],
        data.joint_vel[:, ids] * 0.1,
        target,
        data.root_link_ang_vel_b * 0.25,
        data.projected_gravity_b,
      ],
      dim=-1,
    )

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)
    frame = self._frame(self._processed_actions)
    fresh = self._fresh.unsqueeze(-1).unsqueeze(-1)
    rolled = torch.cat([self._hist[:, 1:], frame.unsqueeze(1)], dim=1)
    self._hist = torch.where(fresh, frame.unsqueeze(1).expand_as(self._hist), rolled)
    self._fresh[:] = False
    with torch.no_grad():
      out = self._uan(self._hist.flatten(1))
    self.correction = (
      out.clamp(-self.cfg.uan_clip, self.cfg.uan_clip) * self.cfg.uan_scale
    )
    self._processed_actions = self._processed_actions + self.correction

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      self._fresh[:] = True
    else:
      self._fresh[env_ids] = True
