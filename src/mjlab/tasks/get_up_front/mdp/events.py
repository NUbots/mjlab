"""Get-up-from-front event terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, sample_uniform

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

__all__ = ["reset_root_face_down"]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reset_root_face_down(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  height_range: tuple[float, float],
  tilt_range: tuple[float, float] = (-0.3, 0.3),
  xy_range: tuple[float, float] = (-0.5, 0.5),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Place the root face down at rest, with random heading.

  The orientation is absolute: pitch ``pi/2`` (plus a random tilt on roll and
  pitch) points the body x-axis at the ground. ``height_range`` is the root height
  above the env origin; the robot drops the rest of the way in the first steps.
  """
  env_ids = resolve_env_ids(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  n = len(env_ids)
  device = env.device

  xy = sample_uniform(*xy_range, (n, 2), device)
  z = sample_uniform(*height_range, (n, 1), device)
  pos = env.scene.env_origins[env_ids] + torch.cat([xy, z], dim=-1)

  roll = sample_uniform(*tilt_range, (n,), device)
  pitch = torch.pi / 2 + sample_uniform(*tilt_range, (n,), device)
  yaw = sample_uniform(-torch.pi, torch.pi, (n,), device)
  quat = quat_from_euler_xyz(roll, pitch, yaw)

  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=device), env_ids=env_ids
  )
