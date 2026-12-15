"""Get-up-from-any-pose metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.metrics_manager import MetricsTermCfg

__all__ = ["get_up_quality"]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class get_up_quality(ManagerTermBase):
  """How fast the robot gets up, and whether it stays up.

  Returns 1 while standing, else 0, so its episode mean is the fraction of time
  spent standing. It also logs these under ``Metrics/``, averaged over the last
  batch of at least ``num_envs`` finished episodes that did not start standing:

  - ``get_up_success``: fraction that stood at any point.
  - ``get_up_time_s``: time until first standing, over those that stood.
  - ``get_up_fall_rate``: fraction of those that stood and then fell within
    ``fall_window_s`` of first standing. An end-of-episode success rate misses
    these when the robot gets up again.
  - ``get_up_peak_vertical_speed`` and ``get_up_peak_angular_speed``: highest
    trunk speeds [m/s, rad/s] up to first standing.

  Params:
      standing_height: Root height above which the robot counts as standing.
      fallen_height: Root height below which it counts as fallen.
      standing_up_min: Minimum uprightness (1 upright, 0 lying) to be standing.
      fallen_up_max: Uprightness below which it counts as fallen.
      fall_window_s: Time after first standing in which a fall is counted.
      asset_cfg: The robot.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    del cfg
    n, device = env.num_envs, env.device
    self._steps = torch.zeros(n, dtype=torch.long, device=device)
    self._started_down = torch.zeros(n, dtype=torch.bool, device=device)
    self._stand_step = torch.full((n,), -1, dtype=torch.long, device=device)
    self._fell = torch.zeros(n, dtype=torch.bool, device=device)
    self._peak_vertical = torch.zeros(n, device=device)
    self._peak_angular = torch.zeros(n, device=device)
    # Sums over the current batch: episodes, stood, time, falls, peak speeds.
    self._batch = torch.zeros(6, device=device)
    self._log: dict[str, torch.Tensor] = {}

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    standing_height: float,
    fallen_height: float,
    standing_up_min: float = 0.9,
    fallen_up_max: float = 0.5,
    fall_window_s: float = 3.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    up = -asset.data.projected_gravity_b[:, 2]
    standing = (height >= standing_height) & (up >= standing_up_min)
    fallen = (height < fallen_height) | (up < fallen_up_max)

    self._steps += 1
    self._started_down |= (self._steps == 1) & ~standing

    rising = self._stand_step < 0
    vertical = asset.data.root_link_lin_vel_w[:, 2].abs()
    angular = asset.data.root_link_ang_vel_w.norm(dim=-1)
    self._peak_vertical = torch.where(
      rising, torch.maximum(self._peak_vertical, vertical), self._peak_vertical
    )
    self._peak_angular = torch.where(
      rising, torch.maximum(self._peak_angular, angular), self._peak_angular
    )
    self._stand_step = torch.where(rising & standing, self._steps, self._stand_step)

    in_window = (self._steps - self._stand_step) * env.step_dt <= fall_window_s
    self._fell |= ~rising & in_window & fallen

    env.extras["log"].update(self._log)
    return standing.float()

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    counted = self._started_down[ids]  # False for envs that have not stepped.
    stood = counted & (self._stand_step[ids] >= 0)
    self._batch += torch.stack(
      [
        counted.sum(),
        stood.sum(),
        (self._stand_step[ids] * stood).sum() * self._env.step_dt,
        (self._fell[ids] & stood).sum(),
        (self._peak_vertical[ids] * counted).sum(),
        (self._peak_angular[ids] * counted).sum(),
      ]
    )
    episodes, num_stood, time, falls, vertical_sum, angular_sum = self._batch
    if episodes >= self.num_envs:
      self._log = {
        "Metrics/get_up_success": num_stood / episodes,
        "Metrics/get_up_peak_vertical_speed": vertical_sum / episodes,
        "Metrics/get_up_peak_angular_speed": angular_sum / episodes,
      }
      # Undefined when nothing stood.
      if num_stood > 0:
        self._log["Metrics/get_up_time_s"] = time / num_stood
        self._log["Metrics/get_up_fall_rate"] = falls / num_stood
      self._batch = torch.zeros_like(self._batch)

    self._steps[ids] = 0
    self._started_down[ids] = False
    self._stand_step[ids] = -1
    self._fell[ids] = False
    self._peak_vertical[ids] = 0.0
    self._peak_angular[ids] = 0.0
