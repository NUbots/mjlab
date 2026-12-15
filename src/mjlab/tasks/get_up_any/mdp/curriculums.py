"""Get-up-from-any-pose curriculum terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg

__all__ = ["assist_force_curriculum", "reward_ramp_after_assist"]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


class assist_force_curriculum:
  """Fade out an assisting force as the policy learns to get up unaided.

  Runs at every reset, before the reset envs' state is cleared, so it sees how
  their episodes ended. An episode counts as a success if it ends with the
  root above ``success_height`` and the trunk upright. Once ``num_envs``
  episodes have ended, if at least ``success_rate`` of them succeeded, the
  ``force`` param of the event ``event_name`` drops by ``force_step``, down to
  zero. Then counting starts again.

  Logs the current force and the last batch's success rate.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self._event_cfg = env.event_manager.get_term_cfg(cfg.params["event_name"])
    self._successes = 0
    self._episodes = 0
    self._last_rate = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    success_height: float,
    success_rate: float,
    force_step: float,
    up_min: float = 0.9,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> dict[str, torch.Tensor]:
    del event_name
    # The env's first reset ends no episode.
    if env.common_step_counter > 0:
      asset: Entity = env.scene[asset_cfg.name]
      height = (
        asset.data.root_link_pos_w[env_ids, 2] - env.scene.env_origins[env_ids, 2]
      )
      up = -asset.data.projected_gravity_b[env_ids, 2]
      self._successes += int(((height >= success_height) & (up >= up_min)).sum())
      self._episodes += len(env_ids)

      if self._episodes >= env.num_envs:
        self._last_rate = self._successes / self._episodes
        if self._last_rate >= success_rate:
          force = self._event_cfg.params["force"]
          self._event_cfg.params["force"] = max(0.0, force - force_step)
        self._successes = 0
        self._episodes = 0

    return {
      "force": torch.tensor(self._event_cfg.params["force"]),
      "success_rate": torch.tensor(self._last_rate),
    }


class reward_ramp_after_assist:
  """Ramp a reward in from zero once the assisting force has faded out.

  Holds the weight of ``reward_name`` at zero while the event ``event_name``
  still applies a force, then raises it linearly to its configured value over
  ``ramp_steps`` env steps. A penalty on moving fast would otherwise teach the
  policy to stay down before it has learned to get up.

  List it after :class:`assist_force_curriculum`. Logs the current weight.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self._event_cfg = env.event_manager.get_term_cfg(cfg.params["event_name"])
    self._reward_cfg = env.reward_manager.get_term_cfg(cfg.params["reward_name"])
    self._final_weight = self._reward_cfg.weight
    self._reward_cfg.weight = 0.0
    self._start_step: int | None = None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    event_name: str,
    ramp_steps: int,
  ) -> torch.Tensor:
    del env_ids, reward_name, event_name
    if self._start_step is None and self._event_cfg.params["force"] <= 0.0:
      self._start_step = env.common_step_counter
    if self._start_step is not None:
      progress = (env.common_step_counter - self._start_step) / ramp_steps
      self._reward_cfg.weight = self._final_weight * min(progress, 1.0)
    return torch.tensor(self._reward_cfg.weight)
