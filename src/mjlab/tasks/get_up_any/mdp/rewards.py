"""Get-up-from-any-pose reward terms.

The "stand well" terms are scaled by :func:`standing_gate`, a soft 0..1 measure of
being upright at standing height, so they do not fight the get-up motion itself.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg

__all__ = [
  "root_height",
  "height_progress",
  "uprightness",
  "standing_gate",
  "standing_posture",
  "standing_still",
  "trunk_speed_over_limit",
  "feet_slip",
  "illegal_ground_contact",
  "ground_contact_after_grace",
  "torque_over_threshold",
  "contact_impact",
  "airborne",
  "joint_vel_over_limit",
  "tilt_free_heading",
  "fall_heading",
  "fall_heading_error",
]

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _ramp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
  return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)


def _height(env: ManagerBasedRlEnv, asset: Entity) -> torch.Tensor:
  """Root height above the env origin (flat terrain only)."""
  return asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


def _up(asset: Entity) -> torch.Tensor:
  """Cosine between body z and world z: 1 upright, 0 lying, -1 upside down."""
  return -asset.data.projected_gravity_b[:, 2]


def root_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Observation: root height above the env origin. Shape [B, 1]."""
  return _height(env, env.scene[asset_cfg.name]).unsqueeze(-1)


def height_progress(
  env: ManagerBasedRlEnv,
  lying_height: float,
  standing_height: float,
  exponent: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """0 at lying height, rising to 1 at standing height as ``ramp ** exponent``.

  An exponent above 1 pays most for the last stretch, so a half-height pose
  such as kneeling earns little of it.
  """
  progress = _ramp(
    _height(env, env.scene[asset_cfg.name]), lying_height, standing_height
  )
  return progress**exponent


def uprightness(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """0 upside down, 0.5 lying, 1 upright."""
  return 0.5 * (1.0 + _up(env.scene[asset_cfg.name]))


def standing_gate(
  env: ManagerBasedRlEnv,
  height_range: tuple[float, float],
  up_range: tuple[float, float] = (0.8, 0.95),
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Soft 0..1 gate: product of height and uprightness ramps."""
  asset: Entity = env.scene[asset_cfg.name]
  return _ramp(_height(env, asset), *height_range) * _ramp(_up(asset), *up_range)


def standing_posture(
  env: ManagerBasedRlEnv,
  std: float,
  height_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Gated exp-kernel reward for matching the default (standing) joint pose."""
  asset: Entity = env.scene[asset_cfg.name]
  err = torch.mean(
    torch.square(
      asset.data.joint_pos[:, asset_cfg.joint_ids]
      - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    ),
    dim=1,
  )
  return standing_gate(env, height_range, asset_cfg=asset_cfg) * torch.exp(
    -err / std**2
  )


def standing_still(
  env: ManagerBasedRlEnv,
  height_range: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Gated squared root linear and angular velocity, to penalize once standing."""
  asset: Entity = env.scene[asset_cfg.name]
  speed = torch.sum(torch.square(asset.data.root_link_lin_vel_b), dim=1) + torch.sum(
    torch.square(asset.data.root_link_ang_vel_b), dim=1
  )
  return standing_gate(env, height_range, asset_cfg=asset_cfg) * speed


def trunk_speed_over_limit(
  env: ManagerBasedRlEnv,
  vertical_limit: float,
  angular_limit: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared trunk speed above each limit, as a fraction of it, summed.

  Covers vertical speed (up or down) and total angular speed, in every posture.
  Free below the limits, and twice a limit costs 1. Horizontal speed is left out:
  pushes set it directly, which the policy cannot help.

  Params:
      vertical_limit: Vertical root speed [m/s] that costs nothing.
      angular_limit: Root angular speed [rad/s] that costs nothing.
      asset_cfg: The robot.
  """
  asset: Entity = env.scene[asset_cfg.name]
  vertical = asset.data.root_link_lin_vel_w[:, 2].abs() / vertical_limit
  angular = asset.data.root_link_ang_vel_w.norm(dim=-1) / angular_limit
  return (vertical - 1.0).clamp(min=0.0).square() + (angular - 1.0).clamp(
    min=0.0
  ).square()


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Sum of squared foot xy speed while the foot touches the ground.

  A foot dragged across the ground while lightly loaded slides freely in sim but
  catches on turf, so getting up must not rely on it. ``asset_cfg.site_ids``
  selects one site per foot, in the order of the contact sensor's primaries.
  """
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  speed = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  env.extras["log"]["Metrics/foot_slip_speed_mean"] = torch.sum(
    speed * in_contact
  ) / torch.clamp(torch.sum(in_contact), min=1)
  return torch.sum(torch.square(speed) * in_contact, dim=1)


def illegal_ground_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Number of disallowed geoms touching the ground.

  The contact sensor's primaries are the geoms that should stay off the ground
  (trunk, head, thighs, ...), one column each, with the terrain as secondary.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  count = (sensor.data.found > 0).float().sum(dim=-1)
  env.extras["log"]["Metrics/illegal_ground_contacts_mean"] = count.mean()
  return count


def ground_contact_after_grace(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  grace_s: tuple[float, float] = (3.0, 4.0),
) -> torch.Tensor:
  """Number of sensed geoms touching the ground, once the grace time is over.

  Scaled by a 0..1 ramp on time since the episode started, from ``grace_s[0]``
  to ``grace_s[1]`` seconds, so knees and hands may push off the ground while
  getting up, but resting on them (kneeling, on all fours) costs. Gating on
  time rather than posture leaves no posture to hide in just short of a gate.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  count = (sensor.data.found > 0).float().sum(dim=-1)
  gate = _ramp(env.episode_length_buf.float() * env.step_dt, *grace_s)
  env.extras["log"]["Metrics/resting_ground_contacts_mean"] = (count * gate).mean()
  return count * gate


def torque_over_threshold(
  env: ManagerBasedRlEnv,
  threshold: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Squared actuator torque above ``threshold``, as a fraction of it, summed.

  Free below ``threshold`` (meant to sit near the motor's continuous rating),
  so normal effort is not taxed, while running near the peak limit is. A joint
  at twice the threshold costs 1.

  Params:
      threshold: Torque [N*m] that costs nothing.
      asset_cfg: The robot, with ``actuator_names`` selecting the joints.
  """
  asset: Entity = env.scene[asset_cfg.name]
  torque = asset.data.actuator_force[:, asset_cfg.actuator_ids].abs()
  excess = ((torque - threshold) / threshold).clamp(min=0.0)
  return torch.sum(torch.square(excess), dim=1)


class contact_impact:
  """Peak contact force above ``threshold``, in body weights, summed over primaries.

  Hard landings and slamming knees into the ground load the leg joints far
  beyond what getting up needs. The peak is taken over every physics substep of
  the env step (the sensor's ``force_history``, with ``history_length`` set to
  the decimation), so short impacts between control steps are not missed. The
  cost is linear in the excess, so a hard hit costs a lot without one swamping
  all other terms.

  Params:
      sensor_name: Contact sensor with one net force per primary
          (``reduce="netforce"``, ``"force"`` in fields, ``history_length > 0``).
      threshold: Force per primary, in body weights, that costs nothing.
      asset_cfg: The robot, whose nominal mass sets the body weight.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset: Entity = env.scene[asset_cfg.name]
    model = env.sim.mj_model
    body_ids = asset.indexing.body_ids.cpu().numpy()
    mass = float(model.body_mass[body_ids].sum())
    self._body_weight = mass * abs(float(model.opt.gravity[2]))

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del asset_cfg  # Used at init.
    sensor: ContactSensor = env.scene[sensor_name]
    history = sensor.data.force_history
    assert history is not None, f"Sensor '{sensor_name}' needs history_length > 0."
    peak = history.norm(dim=-1).amax(dim=-1) / self._body_weight  # [B, primaries]
    env.extras["log"][f"Metrics/{sensor_name}_peak_bw_mean"] = peak.amax(dim=-1).mean()
    return (peak - threshold).clamp(min=0.0).sum(dim=-1)


def airborne(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """1 when no part of the robot touches the ground, else 0.

  The sensor's primary is the whole robot (one net contact), with the terrain as
  secondary. Getting up never needs a flight phase, and landing from one is what
  loads the joints hardest.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  flying = (sensor.data.found == 0).all(dim=-1).float()
  env.extras["log"]["Metrics/airborne_fraction"] = flying.mean()
  return flying


class joint_vel_over_limit:
  """Squared joint speed above a soft limit, as a fraction of the margin, summed.

  Free below ``soft_ratio`` times each joint's rated velocity limit, and a joint
  exactly at its limit costs 1. The simulated actuators have no speed limit, so
  without this a policy can whip joints faster than the real motors can turn
  (and faster than their torque holds up at speed).

  Params:
      velocity_limits: Joint-name regex to rated velocity limit [rad/s]. Only
          the joints matched are penalized.
      soft_ratio: Fraction of the limit that costs nothing.
      asset_cfg: The robot.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    asset: Entity = env.scene[asset_cfg.name]
    ids, _, limits = resolve_matching_names_values(
      cfg.params["velocity_limits"], asset.joint_names
    )
    self._joint_ids = torch.tensor(ids, device=env.device, dtype=torch.long)
    self._limits = torch.tensor(limits, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    velocity_limits: dict[str, float],
    soft_ratio: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    del velocity_limits  # Resolved at init.
    asset: Entity = env.scene[asset_cfg.name]
    speed = asset.data.joint_vel[:, self._joint_ids].abs()
    ratio = speed / self._limits
    env.extras["log"]["Metrics/joint_vel_max_ratio_mean"] = ratio.amax(dim=-1).mean()
    excess = ((ratio - soft_ratio) / (1.0 - soft_ratio)).clamp(min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def tilt_free_heading(quat: torch.Tensor) -> torch.Tensor:
  """Heading [rad] of an orientation with its tilt undone. Shape [B].

  Splits ``quat`` (w, x, y, z) into a yaw about world z followed by the smallest
  rotation that tips body z to where it points (swing-twist), and returns the
  yaw. Falling tips the robot about a horizontal axis, so this is the heading
  it had standing before the fall: face down with the head to +x and face up
  with the feet to +x both give 0. It is also the heading it faces once up from
  that pose, without turning: rolling over from face down to face up turns it
  by pi. Unlike the yaw of body x, it is well defined lying down, and only
  breaks down standing on its head.
  """
  return 2.0 * torch.atan2(quat[..., 3], quat[..., 0])


def _root_quat_from_qpos(asset: Entity, env_ids: torch.Tensor | slice) -> torch.Tensor:
  """Root quaternion read from qpos, valid right after a reset writes it."""
  return asset.data.data.qpos[:, asset.indexing.free_joint_q_adr[3:7]][env_ids]


class fall_heading:
  """Gated reward for standing up facing the heading the robot fell with.

  The heading of the start pose (see :func:`tilt_free_heading`) is recorded at
  each reset, so a localization estimate carried through the fall still holds
  once the robot is up. The reward is scaled by :func:`standing_gate`, so it is
  zero until the robot is upright at standing height: any get-up is free,
  including rolling over, which leaves the robot facing the wrong way, and the
  robot can then turn on the spot to face its fall heading.

  The reward mixes two shapes of the heading error ``err``: a coarse
  ``(1 + cos(err)) / 2``, whose slope reaches all the way to 180 degrees off so
  a robot facing backwards still learns which way to turn, and a fine
  ``exp(-(err / std)^2)``, which pays for lining up closely.

  Params:
      std: Heading error [rad] at which the fine part falls to ``1/e``.
      coarse_weight: Share of the coarse part, 0..1.
      height_range: Height ramp of the standing gate.
      asset_cfg: The robot.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", _DEFAULT_ASSET_CFG)
    self._asset: Entity = env.scene[asset_cfg.name]
    self.reference = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    # Reset events have written qpos, but xquat is stale until the next forward.
    quat = _root_quat_from_qpos(self._asset, env_ids)
    self.reference[env_ids] = tilt_free_heading(quat)

  def error(self) -> torch.Tensor:
    """Wrapped heading error from the reference [rad]. Shape [B]."""
    heading = tilt_free_heading(self._asset.data.root_link_quat_w)
    return wrap_to_pi(heading - self.reference)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    height_range: tuple[float, float],
    coarse_weight: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    err = self.error()
    gate = standing_gate(env, height_range, asset_cfg=asset_cfg)
    env.extras["log"]["Metrics/fall_heading_error_standing"] = torch.sum(
      err.abs() * gate
    ) / gate.sum().clamp(min=1e-6)
    coarse = 0.5 * (1.0 + torch.cos(err))
    fine = torch.exp(-torch.square(err / std))
    return gate * (coarse_weight * coarse + (1.0 - coarse_weight) * fine)


def fall_heading_error(
  env: ManagerBasedRlEnv, reward_name: str = "fall_heading"
) -> torch.Tensor:
  """Observation: sin and cos of the heading error of :class:`fall_heading`.

  Reads the reference the reward term recorded at reset. Shape [B, 2].
  """
  # The observation manager is built, and probes each term for its shape,
  # before the reward manager exists.
  if not hasattr(env, "reward_manager"):
    return torch.zeros(env.num_envs, 2, device=env.device)
  term = env.reward_manager.get_term_cfg(reward_name).func
  assert isinstance(term, fall_heading)
  err = term.error()
  return torch.stack([torch.sin(err), torch.cos(err)], dim=-1)
