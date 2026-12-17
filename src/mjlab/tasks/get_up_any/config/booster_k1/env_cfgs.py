"""Booster K1 get-up-from-any-pose environment configuration.

As in the K1 velocity task, the head is left to the vision system: the policy
commands and observes only the 20 leg and arm joints, and the head actuators
hold the default pose.
"""

from dataclasses import replace

import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots import K1_ACTION_SCALE, get_k1_robot_cfg
from mjlab.asset_zoo.robots.booster_k1.k1_constants import (
  ACTUATOR_ANKLE,
  ACTUATOR_E4310,
  ACTUATOR_E4315,
  ACTUATOR_E6408,
  ACTUATOR_E6416,
  ACTUATOR_R14,
)
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.get_up_any.get_up_any_env_cfg import make_get_up_any_env_cfg
from mjlab.tasks.velocity.config.booster_k1.env_cfgs import K1_POLICY_JOINT_REGEX

_HEAD_ACTUATORS = ("AAHead_yaw", "Head_pitch")

# Collision geoms allowed to touch the ground while getting up; every other
# collision geom is penalized on ground contact.
_GROUND_OK_GEOMS = (
  r".*_foot_collision",
  r".*_shin_collision",
  r".*_knee_collision",
  r".*_hand_collision",
  r".*_hand_end_collision",
)

# Root (Trunk) height in the HOME keyframe.
K1_STANDING_HEIGHT = 0.518
# Root height once the robot has settled face down or face up.
K1_LYING_HEIGHT = 0.08
# Settled falls with the root above this (sitting, propped on an arm) are not
# kept as start states. Lying on a side puts the root a little above lying flat.
K1_LYING_MAX_HEIGHT = 0.2
# Root height at the start of each fall that builds the settled-state bank:
# clear of the ground in any orientation, upright included, with the random
# joint pose.
K1_SPAWN_HEIGHT_RANGE = (0.6, 0.65)
# Initial upward pull on the trunk while learning: about 60% of the robot's
# 19.8 kg weight, enough to help it up but not to lift it.
K1_ASSIST_FORCE = 120.0

# Booster's published K1 spec gives 60 N*m as the peak joint torque. The model's
# effort limits (112 N*m knee, 76 hip roll, 68 hip pitch) come from Booster's
# URDF and are far above it, so policies trained on them lean on torque the
# real motors cannot give without damage. Cap every joint at the published peak.
K1_PEAK_TORQUE = 60.0
# Booster publishes no continuous rating. Half the peak is a typical
# continuous/peak ratio for these quasi-direct-drive motors; torque above it is
# penalized (see the knee_torque and leg_torque rewards).
K1_CONTINUOUS_TORQUE = 30.0
# Rated motor speeds [rad/s] of the 20 policy joints, from Booster's actuator
# library. Speed above 80% of these is penalized (see joint_vel_limits).
K1_VELOCITY_LIMITS = {
  ".*_Hip_Pitch": ACTUATOR_E6408.velocity_limit,
  ".*_Hip_Roll": ACTUATOR_E4315.velocity_limit,
  ".*_Hip_Yaw": ACTUATOR_E4310.velocity_limit,
  ".*_Knee_Pitch": ACTUATOR_E6416.velocity_limit,
  ".*_Ankle_(Pitch|Roll)": ACTUATOR_ANKLE.velocity_limit,
  ".*_(Shoulder_Pitch|Shoulder_Roll|Elbow_Pitch|Elbow_Yaw)": (
    ACTUATOR_R14.velocity_limit
  ),
}
# K1 models disagree on the arms: Booster's own stops elbow yaw at 0 and has
# thicker hands that end 6 cm shorter, while ours lets elbow yaw reach 0.78 and
# adds a sphere at the hand tip. A policy trained on ours alone pushed up off its
# hands in a way that failed on the other, so training covers both. Independent
# random values rarely land near Booster's arms on every count, and the failure
# barely shows between the two, so a share of envs get exactly Booster's arms.
K1_BOOSTER_ARMS_FRACTION = 0.4
K1_ELBOW_YAW_INNER_LIMIT = (0.0, 0.78)  # Mirrored on the right arm.
K1_HAND_RADIUS_SCALE = (1.0, 1.45)  # 21 to 31 mm.
K1_HAND_HALF_LENGTH_SCALE = (1.0, 1.75)  # 40 to 70 mm.
K1_HAND_TIP_SHIFT = 0.055  # Furthest the tip sphere moves in towards the elbow [m].
_KNEE_ACTUATORS = (".*_Knee_Pitch",)
_LOADED_LEG_ACTUATORS = (".*_Hip_Pitch", ".*_Hip_Roll")


def _robot_cfg() -> EntityCfg:
  """The K1 with every effort limit capped at the published peak torque."""
  robot = get_k1_robot_cfg()
  assert robot.articulation is not None
  actuators = []
  for a in robot.articulation.actuators:
    assert isinstance(a, BuiltinPositionActuatorCfg)
    assert a.effort_limit is not None
    actuators.append(replace(a, effort_limit=min(a.effort_limit, K1_PEAK_TORQUE)))
  robot.articulation = replace(robot.articulation, actuators=tuple(actuators))
  return robot


def _policy_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=(K1_POLICY_JOINT_REGEX,))


def _set_booster_arms(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, fraction: float
) -> None:
  """Give a random ``fraction`` of envs the arms of Booster's own K1 model.

  Overwrites what the other arm randomization terms set, so list it after them.
  Those terms also register the model fields written here.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
  if len(env_ids) == 0:
    return

  def resolved(cfg: SceneEntityCfg) -> SceneEntityCfg:
    cfg.resolve(env.scene)
    return cfg

  radius, half_length = K1_HAND_RADIUS_SCALE[1], K1_HAND_HALF_LENGTH_SCALE[1]
  dr.geom_size(
    env,
    env_ids,
    {0: (radius, radius), 1: (half_length, half_length)},
    resolved(SceneEntityCfg("robot", geom_names=(r".*_hand_collision",))),
    operation="scale",
  )
  limit = K1_ELBOW_YAW_INNER_LIMIT[0]
  for side, limit_axis, shift in (
    ("left", 1, -K1_HAND_TIP_SHIFT),
    ("right", 0, K1_HAND_TIP_SHIFT),
  ):
    dr.geom_pos(
      env,
      env_ids,
      {1: (shift, shift)},
      resolved(SceneEntityCfg("robot", geom_names=(f"{side}_hand_end_collision",))),
      operation="add",
    )
    dr.joint_limits(
      env,
      env_ids,
      {limit_axis: (limit, limit)},
      resolved(
        SceneEntityCfg("robot", joint_names=(f"{side.capitalize()}_Elbow_Yaw",))
      ),
      operation="abs",
    )


def _arm_randomization() -> dict[str, EventTermCfg]:
  """Vary hand shape, reach and elbow yaw travel, fixed per env for the run."""
  lo, hi = K1_ELBOW_YAW_INNER_LIMIT
  events = {
    "hand_size": EventTermCfg(
      mode="startup",
      func=dr.geom_size,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_hand_collision",)),
        "operation": "scale",
        "ranges": {0: K1_HAND_RADIUS_SCALE, 1: K1_HAND_HALF_LENGTH_SCALE},
      },
    ),
  }
  # The arms are mirrored: the left hand points along +y and its elbow yaw stops
  # at the upper limit, the right along -y and at the lower.
  for side, limit_axis, limit, shift in (
    ("left", 1, (lo, hi), (-K1_HAND_TIP_SHIFT, 0.0)),
    ("right", 0, (-hi, -lo), (0.0, K1_HAND_TIP_SHIFT)),
  ):
    events[f"{side}_hand_tip"] = EventTermCfg(
      mode="startup",
      func=dr.geom_pos,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", geom_names=(f"{side}_hand_end_collision",)
        ),
        "operation": "add",
        "ranges": {1: shift},
      },
    )
    events[f"{side}_elbow_yaw_limit"] = EventTermCfg(
      mode="startup",
      func=dr.joint_limits,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", joint_names=(f"{side.capitalize()}_Elbow_Yaw",)
        ),
        "operation": "abs",
        "ranges": {limit_axis: limit},
      },
    )
  events["booster_arms"] = EventTermCfg(
    mode="startup",
    func=_set_booster_arms,
    params={"fraction": K1_BOOSTER_ARMS_FRACTION},
  )
  return events


def booster_k1_get_up_any_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 get-up-from-any-pose configuration."""
  cfg = make_get_up_any_env_cfg(
    lying_height=K1_LYING_HEIGHT,
    standing_height=K1_STANDING_HEIGHT,
    spawn_height_range=K1_SPAWN_HEIGHT_RANGE,
    assist_force=K1_ASSIST_FORCE,
    lying_max_height=K1_LYING_MAX_HEIGHT,
  )

  cfg.scene.entities = {"robot": _robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
      fields=("found",),
      reduce="none",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(
        mode="subtree",
        pattern=r"^(left_foot_link|right_foot_link)$",
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      # One entry per physics substep, for foot_impact.
      history_length=cfg.decimation,
    ),
    ContactSensorCfg(
      name="knee_ground_contact",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_(knee|shin)_collision",
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      # One entry per physics substep, for knee_impact.
      history_length=cfg.decimation,
    ),
    ContactSensorCfg(
      name="ground_contact",
      primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="netforce",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="resting_ground_contact",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_(knee|shin|hand|hand_end)_collision",
        entity="robot",
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="none",
      num_slots=1,
    ),
    ContactSensorCfg(
      name="illegal_ground_contact",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_collision",
        entity="robot",
        exclude=_GROUND_OK_GEOMS,
      ),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="none",
      num_slots=1,
    ),
  )

  # Policy drives legs + arms only.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = (K1_POLICY_JOINT_REGEX,)
  joint_pos_action.scale = {
    name: scale
    for name, scale in K1_ACTION_SCALE.items()
    if name not in _HEAD_ACTUATORS
  }
  for group in ("actor", "critic"):
    for term_name in ("joint_pos", "joint_vel"):
      cfg.observations[group].terms[term_name].params["asset_cfg"] = _policy_cfg()
  cfg.events["reset_settled"].params["asset_cfg"] = _policy_cfg()
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = tuple(
    f"{side}_foot_collision" for side in ("left", "right")
  )
  cfg.events["base_com"].params["asset_cfg"].body_names = ("Trunk",)
  cfg.events["assist_force"].params["asset_cfg"].body_names = ("Trunk",)
  cfg.events.update(_arm_randomization())
  cfg.rewards["feet_slip"].params["asset_cfg"].site_names = (
    "left_foot",
    "right_foot",
  )
  cfg.rewards["standing_posture"].params["asset_cfg"] = _policy_cfg()
  cfg.rewards["dof_pos_limits"].params["asset_cfg"] = _policy_cfg()
  for term_name, actuators in (
    ("knee_torque", _KNEE_ACTUATORS),
    ("leg_torque", _LOADED_LEG_ACTUATORS),
  ):
    cfg.rewards[term_name].params["threshold"] = K1_CONTINUOUS_TORQUE
    cfg.rewards[term_name].params["asset_cfg"] = SceneEntityCfg(
      "robot", actuator_names=list(actuators)
    )

  cfg.rewards["joint_vel_limits"].params["velocity_limits"] = K1_VELOCITY_LIMITS

  cfg.viewer.body_name = "Trunk"

  if play:
    cfg.observations["actor"].enable_corruption = False
    # Play runs few envs; a small bank keeps startup quick.
    cfg.events["reset_settled"].params["bank_size"] = 8
    # Always show the get-up.
    cfg.events["reset_settled"].params["standing_fraction"] = 0.0
    cfg.events.pop("push_robot", None)
    cfg.curriculum.pop("dr_push_robot", None)
    # Play shows the policy unaided.
    cfg.events.pop("assist_force", None)
    cfg.curriculum.pop("assist_force", None)
    cfg.curriculum.pop("trunk_speed", None)

  return cfg
