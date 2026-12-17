"""Get-up-from-any-pose event terms."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.events import resolve_env_ids
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_apply_inverse,
  quat_from_euler_xyz,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

__all__ = [
  "reset_root_any_orientation",
  "ResetFromSettledStates",
  "apply_assist_force",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def reset_root_any_orientation(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  height_range: tuple[float, float],
  roll_range: tuple[float, float] = (-math.pi, math.pi),
  pitch_range: tuple[float, float] = (-math.pi, math.pi),
  xy_range: tuple[float, float] = (-0.5, 0.5),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Place the root at rest with random roll, pitch and heading.

  Roll and pitch are absolute (XYZ Euler, then yaw about world z): pitch
  ``pi/2`` is face down, ``-pi/2`` face up, roll ``+-pi/2`` on a side, and 0
  upright. The defaults cover every orientation; narrow them to bias the start
  pose. ``height_range`` is the root height above the env origin; the robot
  drops the rest of the way in the first steps.
  """
  env_ids = resolve_env_ids(env, env_ids)
  asset: Entity = env.scene[asset_cfg.name]
  n = len(env_ids)
  device = env.device

  xy = sample_uniform(*xy_range, (n, 2), device)
  z = sample_uniform(*height_range, (n, 1), device)
  pos = env.scene.env_origins[env_ids] + torch.cat([xy, z], dim=-1)

  roll = sample_uniform(*roll_range, (n,), device)
  pitch = sample_uniform(*pitch_range, (n,), device)
  yaw = sample_uniform(-torch.pi, torch.pi, (n,), device)
  quat = quat_from_euler_xyz(roll, pitch, yaw)

  asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=device), env_ids=env_ids
  )


def _reset_standing(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  xy_range: tuple[float, float],
  joint_range: tuple[float, float],
  asset_cfg: SceneEntityCfg,
) -> None:
  """Place the robot in its default standing pose, with random heading."""
  asset: Entity = env.scene[asset_cfg.name]
  n = len(env_ids)
  device = env.device

  root = asset.data.default_root_state[env_ids].clone()
  zeros = torch.zeros(n, device=device)
  yaw = quat_from_euler_xyz(zeros, zeros, sample_uniform(-math.pi, math.pi, n, device))
  root[:, :2] += sample_uniform(*xy_range, (n, 2), device)
  root[:, :3] += env.scene.env_origins[env_ids]
  root[:, 3:7] = quat_mul(yaw, root[:, 3:7])
  root[:, 7:] = 0.0

  assert asset.data.default_joint_pos is not None
  assert asset.data.soft_joint_pos_limits is not None
  joint_pos = asset.data.default_joint_pos[env_ids].clone()
  ids = asset_cfg.joint_ids
  joint_pos[:, ids] += sample_uniform(*joint_range, joint_pos[:, ids].shape, device)
  limits = asset.data.soft_joint_pos_limits[env_ids]
  joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])

  asset.write_root_link_pose_to_sim(root[:, :7], env_ids=env_ids)
  asset.write_root_link_velocity_to_sim(root[:, 7:], env_ids=env_ids)
  asset.write_joint_state_to_sim(
    joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids
  )


class ResetFromSettledStates(ManagerTermBase):
  """Reset to a robot already lying at rest, from a bank of settled states.

  Dropping the robot from clear of the ground at every reset gives the policy
  the fall as a free head start: it learns to use the drop's momentum and can
  roll over mid-air. Instead, on its first call (the env's initial full reset)
  this term simulates every env falling from a random orientation while holding
  a random joint pose for ``settle_time_s``, and keeps the states that end lying
  on the ground: face down, face up, on a side, or anywhere between.
  Each reset then samples a state from that bank, with a fresh random heading
  and position, so episodes start from the robot lying still on the ground.

  A ``standing_fraction`` of resets instead start in the default standing pose,
  so the policy also learns to hold a stand under action noise and pushes, and
  the critic learns early how much standing is worth.

  Settled states are recorded relative to the env origin. Rotating one about
  the world z-axis gives an equally valid state on flat ground, so the bank only
  needs to cover body and joint configurations.

  Params:
      bank_size: Minimum number of simulated falls. Rounds of ``num_envs``
          falls are run until at least this many are done.
      settle_time_s: Simulated time of each fall.
      height_range: Root height at the start of a fall, clear of the ground.
      roll_range: Random absolute roll at the start of a fall.
      pitch_range: Random absolute pitch at the start of a fall (``pi/2`` is
          face down, ``-pi/2`` face up).
      joint_position_range: Offset from the default pose, for the joints in
          ``asset_cfg``, that each fall holds as its PD target.
      lying_max_height: Maximum settled root height for a state to be kept,
          so falls that end sitting or propped up are dropped.
      xy_range: Random root xy offset from the env origin at reset.
      standing_fraction: Probability that a reset starts standing instead.
      standing_joint_range: Joint offset from the default pose for standing
          starts, for the joints in ``asset_cfg``.
      asset_cfg: The robot, with the joints to randomize.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self._bank: dict[str, torch.Tensor] | None = None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    bank_size: int,
    settle_time_s: float,
    height_range: tuple[float, float],
    roll_range: tuple[float, float],
    pitch_range: tuple[float, float],
    joint_position_range: tuple[float, float],
    lying_max_height: float,
    xy_range: tuple[float, float] = (-0.5, 0.5),
    standing_fraction: float = 0.0,
    standing_joint_range: tuple[float, float] = (-0.05, 0.05),
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> None:
    env_ids = resolve_env_ids(env, env_ids)
    if self._bank is None:
      # Building steps every env, so it must happen on a full reset.
      if len(env_ids) != env.num_envs:
        raise RuntimeError(
          "ResetFromSettledStates builds its state bank on the first reset, "
          "which must cover all envs."
        )
      self._bank = self._build_bank(
        env,
        bank_size,
        settle_time_s,
        height_range,
        roll_range,
        pitch_range,
        joint_position_range,
        lying_max_height,
        asset_cfg,
      )
    standing = torch.rand(len(env_ids), device=env.device) < standing_fraction
    if (~standing).any():
      self._apply(env, env_ids[~standing], xy_range, asset_cfg)
    if standing.any():
      _reset_standing(env, env_ids[standing], xy_range, standing_joint_range, asset_cfg)

  def _build_bank(
    self,
    env: ManagerBasedRlEnv,
    bank_size: int,
    settle_time_s: float,
    height_range: tuple[float, float],
    roll_range: tuple[float, float],
    pitch_range: tuple[float, float],
    joint_position_range: tuple[float, float],
    lying_max_height: float,
    asset_cfg: SceneEntityCfg,
  ) -> dict[str, torch.Tensor]:
    asset: Entity = env.scene[asset_cfg.name]
    device = env.device
    num_steps = round(settle_time_s / env.physics_dt)
    num_rounds = math.ceil(bank_size / env.num_envs)
    assert asset.data.default_joint_pos is not None
    assert asset.data.soft_joint_pos_limits is not None

    states: list[dict[str, torch.Tensor]] = []
    for _ in range(num_rounds):
      env.sim.reset()
      env.scene.reset()
      reset_root_any_orientation(
        env,
        None,
        height_range,
        roll_range,
        pitch_range,
        xy_range=(0.0, 0.0),
        asset_cfg=asset_cfg,
      )
      # Hold a random pose through the fall.
      joint_pos = asset.data.default_joint_pos.clone()
      ids = asset_cfg.joint_ids
      joint_pos[:, ids] += sample_uniform(
        *joint_position_range, joint_pos[:, ids].shape, device
      )
      limits = asset.data.soft_joint_pos_limits
      joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])
      asset.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
      asset.set_joint_position_target(joint_pos)

      for _ in range(num_steps):
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(dt=env.physics_dt)
      env.sim.forward()

      quat = asset.data.root_link_quat_w
      height = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
      keep = height <= lying_max_height
      states.append(
        {
          "pos": (asset.data.root_link_pos_w - env.scene.env_origins)[keep],
          "quat": quat[keep],
          "vel": asset.data.root_link_vel_w[keep],
          "joint_pos": asset.data.joint_pos[keep],
          "joint_vel": asset.data.joint_vel[keep],
        }
      )

    # Leave no trace of the falls in actuator targets or delay buffers.
    env.sim.reset()
    env.scene.reset()

    bank = {k: torch.cat([s[k] for s in states]) for k in states[0]}
    num_kept = len(bank["pos"])
    num_falls = num_rounds * env.num_envs
    if num_kept == 0:
      raise RuntimeError(
        f"No settled state ended lying (lying_max_height={lying_max_height})."
      )
    # Gravity along body +x is face down, along -x face up.
    down = torch.tensor([0.0, 0.0, -1.0], device=device).expand(num_kept, 3)
    gx = quat_apply_inverse(bank["quat"], down)[:, 0]
    face_down = (gx >= 0.7).float().mean().item()
    face_up = (gx <= -0.7).float().mean().item()
    speed = bank["vel"].norm(dim=-1).max().item()
    print(
      f"[INFO] Settled-state bank: kept {num_kept}/{num_falls} lying falls "
      f"after {settle_time_s:.1f} s ({face_down:.0%} face down, {face_up:.0%} "
      f"face up, the rest between); mean root height "
      f"{bank['pos'][:, 2].mean().item():.3f} m, max root speed {speed:.3f}."
    )
    return bank

  def _apply(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    xy_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
  ) -> None:
    assert self._bank is not None
    asset: Entity = env.scene[asset_cfg.name]
    n = len(env_ids)
    device = env.device
    idx = torch.randint(len(self._bank["pos"]), (n,), device=device)

    # Turn the settled state about world z and move it to a random spot.
    zeros = torch.zeros(n, device=device)
    yaw = quat_from_euler_xyz(
      zeros, zeros, sample_uniform(-math.pi, math.pi, n, device)
    )
    pos = quat_apply(yaw, self._bank["pos"][idx])
    pos[:, :2] += sample_uniform(*xy_range, (n, 2), device)
    pos += env.scene.env_origins[env_ids]
    quat = quat_mul(yaw, self._bank["quat"][idx])
    vel = self._bank["vel"][idx]
    vel = torch.cat([quat_apply(yaw, vel[:, :3]), quat_apply(yaw, vel[:, 3:])], dim=-1)

    asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(vel, env_ids=env_ids)
    # The state may come from an env whose randomized joint limits were wider.
    limits = env.sim.model.jnt_range[:, asset.indexing.joint_ids][env_ids]
    joint_pos = self._bank["joint_pos"][idx].clamp(limits[..., 0], limits[..., 1])
    asset.write_joint_state_to_sim(
      joint_pos, self._bank["joint_vel"][idx], env_ids=env_ids
    )


def apply_assist_force(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  force: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> None:
  """Pull one body straight up with ``force`` newtons, in every env.

  Use with ``mode="step"``: ``xfrc_applied`` is cleared on reset, so the force
  is written every env step. Meant to be faded to zero by
  :class:`assist_force_curriculum` as the policy learns to get up unaided.
  ``asset_cfg.body_names`` must select exactly one body.
  """
  del env_ids  # Applied to every env.
  asset: Entity = env.scene[asset_cfg.name]
  body_ids = asset_cfg.body_ids
  forces = torch.zeros(env.num_envs, 1, 3, device=env.device)
  forces[..., 2] = force
  asset.write_external_wrench_to_sim(
    forces,
    torch.zeros_like(forces),
    body_ids=body_ids if isinstance(body_ids, list) else None,
  )
