"""Booster K1 get-up-from-front environment configuration.

As in the K1 velocity task, the head is left to the vision system: the policy
commands and observes only the 20 leg and arm joints, and the head actuators
hold the default pose.
"""

from mjlab.asset_zoo.robots import K1_ACTION_SCALE, get_k1_robot_cfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.get_up_front.get_up_front_env_cfg import make_get_up_front_env_cfg
from mjlab.tasks.velocity.config.booster_k1.env_cfgs import K1_POLICY_JOINT_REGEX

_HEAD_ACTUATORS = ("AAHead_yaw", "Head_pitch")

# Root (Trunk) height in the HOME keyframe.
K1_STANDING_HEIGHT = 0.518
# Root height once the robot has settled face down.
K1_LYING_HEIGHT = 0.08
# Root height at reset: clear of the ground; the robot drops and settles.
K1_SPAWN_HEIGHT_RANGE = (0.28, 0.32)


def _policy_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=(K1_POLICY_JOINT_REGEX,))


def booster_k1_get_up_front_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 get-up-from-front configuration."""
  cfg = make_get_up_front_env_cfg(
    lying_height=K1_LYING_HEIGHT,
    standing_height=K1_STANDING_HEIGHT,
    spawn_height_range=K1_SPAWN_HEIGHT_RANGE,
  )

  cfg.scene.entities = {"robot": get_k1_robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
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
  cfg.events["reset_robot_joints"].params["asset_cfg"] = _policy_cfg()
  cfg.rewards["standing_posture"].params["asset_cfg"] = _policy_cfg()
  cfg.rewards["dof_pos_limits"].params["asset_cfg"] = _policy_cfg()

  cfg.viewer.body_name = "Trunk"

  if play:
    cfg.observations["actor"].enable_corruption = False

  return cfg
