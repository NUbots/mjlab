"""Booster K1 walk on the ball skills' setup.

Our own walk, so it hands over to and from the ball skills with nothing to
convert: the same robot (real PD gains, motor torque-speed limits, collision
set, head default pitched down at 0.5 rad), the same actor observation terms
with a 3-step history, and the same action scales and default pose. Two
differences: the walk drives the 20 leg and arm joints but not the head, and its
command: a twist ``(vx, vy, wz)`` in the body
frame instead of a ball velocity, with forward, backward, sideways (strafe) and
turning commands, widened in stages (``WALK_STAGES``).

Rewards: velocity tracking (exponential kernels plus the attainment terms of
the K1 velocity task) and the dribble's style terms (pose, foot clearance and
swing height, slip, smoothness, self-collisions, arm posture, arms kept down at
low speed, feet apart). No ball.

The head is kept separate (requested 2026-11-21): the walk neither commands nor
observes it, so anything on the robot may move it. In training a stand-in
controller (``HeadMotionCommand``) moves it to random targets, so the walk
learns to balance whatever the head does.

Actor input per step: angular velocity 3, gravity 3, joint positions 20, joint
velocities 20, previous action 20, twist command 3 = 69; three steps, oldest
first, so 207 numbers. Output: 20 numbers, legs and arms, in the robot's joint
order with the head left out.
"""

import os

from mjlab.asset_zoo.robots import K1_ACTION_SCALE
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.dribbling.config.booster_k1.env_cfgs import (
  BALL_RADIUS,
  CAMERA_HFOV_DEG,
  CAMERA_OFFSET,
  CAMERA_VFOV_DEG,
  HISTORY_LENGTH,
  _add_foot_ball_pairs,
  _ball_camera_term,
  _camera_cfg,
  get_ball_spec,
  k1_ball_skill_robot_cfg,
)
from mjlab.tasks.velocity.config.booster_k1.env_cfgs import (
  K1_POLICY_JOINT_REGEX,
  booster_k1_flat_env_cfg,
)
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg, VelocityStage

COMMAND_NAME = "twist"

# Fine-tuning a trained walk: the full command envelope from the start (the
# stages restart with each run), no heading commands (their small turn rates
# left moderate turns under-trained) and a stronger turn-rate reward. Off
# unless MJLAB_K1_WALK_FINETUNE=1.
FINETUNE = os.environ.get("MJLAB_K1_WALK_FINETUNE", "0") == "1"
_STEPS_PER_ITER = 24

WALK_STAGES: list[VelocityStage] = [
  {
    "step": 0,
    "lin_vel_x": (-0.3, 0.5),
    "lin_vel_y": (-0.2, 0.2),
    "ang_vel_z": (-0.5, 0.5),
  },
  {
    "step": 1_000 * _STEPS_PER_ITER,
    "lin_vel_x": (-0.5, 0.8),
    "lin_vel_y": (-0.3, 0.3),
    "ang_vel_z": (-0.8, 0.8),
  },
  {
    "step": 2_000 * _STEPS_PER_ITER,
    "lin_vel_x": (-0.6, 1.0),
    "lin_vel_y": (-0.4, 0.4),
    "ang_vel_z": (-1.0, 1.0),
  },
  {
    "step": 3_000 * _STEPS_PER_ITER,
    "lin_vel_x": (-0.8, 1.3),
    "lin_vel_y": (-0.5, 0.5),
    "ang_vel_z": (-1.3, 1.3),
  },
  {
    "step": 4_000 * _STEPS_PER_ITER,
    "lin_vel_x": (-0.8, 1.5),
    "lin_vel_y": (-0.6, 0.6),
    "ang_vel_z": (-1.5, 1.5),
  },
]
"""Command envelope, widened in steps from a gentle walk. The top end is about
what the dribble reaches with the ball (1.5 m/s)."""

_HEAD_ACTION_SCALE_KEYS = ("AAHead_yaw", "Head_pitch")


def booster_k1_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 flat-ground walk on the ball skills' setup."""
  cfg = booster_k1_flat_env_cfg(play=play)

  ##
  # Scene: the ball skills' robot, no ball.
  ##

  robot_cfg, _ = k1_ball_skill_robot_cfg()
  cfg.scene.entities = {"robot": robot_cfg}
  cfg.sim.njmax = 500
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (self_collision,)

  ##
  # Command: forward / backward, strafe and turn.
  ##

  twist = cfg.commands[COMMAND_NAME]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_standing_envs = 0.1
  twist.rel_forward_envs = 0.1
  twist.rel_heading_envs = 0.3
  twist.resampling_time_range = (3.0, 8.0)

  # The head, moved by a stand-in for whatever drives it on the robot.
  cfg.commands["head"] = mdp.HeadMotionCommandCfg(resampling_time_range=(1.0, 3.0))

  ##
  # Observations: the ball skills' layout with the twist as the command and
  # the head left out.
  ##

  policy_joints = SceneEntityCfg("robot", joint_names=(K1_POLICY_JOINT_REGEX,))
  cfg.observations.pop("history", None)
  for group in (cfg.observations["actor"], cfg.observations["critic"]):
    for term_name in ("joint_pos", "joint_vel"):
      group.terms[term_name].params["asset_cfg"] = policy_joints
    # Renamed so the mirror table knows it is (vx, vy, wz), not a ball command.
    group.terms["twist_command"] = group.terms.pop("command")
    group.history_length = HISTORY_LENGTH
    group.flatten_history_dim = True

  ##
  # Actions: legs and arms, not the head.
  ##

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = (K1_POLICY_JOINT_REGEX,)
  joint_pos_action.scale = {
    name: scale
    for name, scale in K1_ACTION_SCALE.items()
    if name not in _HEAD_ACTION_SCALE_KEYS
  }

  ##
  # Events.
  ##

  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=(".*",)
  )
  cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)

  ##
  # Rewards: velocity tracking plus the dribble's style terms.
  ##

  for name in (
    "air_time",
    "gait_phase_regularity",
    "foot_flat",
    "feet_distance",
    "action_acc_l2",
  ):
    cfg.rewards.pop(name, None)

  cfg.rewards["upright"].weight = 1.0
  pose = cfg.rewards["pose"]
  pose.weight = 1.0
  pose.params["asset_cfg"].joint_names = (K1_POLICY_JOINT_REGEX,)
  body = r".*(Hip|Knee|Ankle|Shoulder|Elbow).*"
  pose.params["std_standing"] = {body: 0.05}
  pose.params["std_walking"] = {
    r".*Hip_Pitch.*": 0.3,
    r".*Hip_Roll.*": 0.15,
    r".*Hip_Yaw.*": 0.2,
    r".*Knee.*": 0.35,
    r".*Ankle_Pitch.*": 0.25,
    r".*Ankle_Roll.*": 0.1,
    r".*Shoulder_Pitch.*": 0.15,
    r".*Shoulder_Roll.*": 0.15,
    r".*Elbow.*": 0.15,
  }
  pose.params["std_running"] = {
    r".*Hip_Pitch.*": 0.5,
    r".*Hip_Roll.*": 0.2,
    r".*Hip_Yaw.*": 0.25,
    r".*Knee.*": 0.6,
    r".*Ankle_Pitch.*": 0.35,
    r".*Ankle_Roll.*": 0.15,
    r".*Shoulder_Pitch.*": 0.5,
    r".*Shoulder_Roll.*": 0.2,
    r".*Elbow.*": 0.35,
  }
  pose.params["walking_threshold"] = 0.05
  pose.params["running_threshold"] = 0.8

  cfg.rewards["dof_pos_limits"].params["asset_cfg"] = policy_joints
  clearance = cfg.rewards["foot_clearance"]
  clearance.weight = -2.0
  clearance.params["power"] = 1
  clearance.params["only_below"] = False
  clearance.params["target_height"] = 0.08
  cfg.rewards["foot_swing_height"].weight = -0.25
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.08
  cfg.rewards["foot_slip"].weight = -0.1
  cfg.rewards["action_rate_l2"].weight = -0.1
  cfg.rewards["body_ang_vel"].weight = -0.05
  cfg.rewards["angular_momentum"].weight = -0.02
  cfg.rewards["soft_landing"].weight = -1e-5
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": "self_collision", "force_threshold": 10.0},
  )
  cfg.rewards["arm_posture"] = RewardTermCfg(
    func=mdp.arm_posture,
    weight=-1.0,
    params={
      "deadband": 0.5,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*Shoulder.*",)),
    },
  )
  # As the dribble v13b: arms down while walking slowly or standing.
  cfg.rewards["arm_posture_slow"] = RewardTermCfg(
    func=mdp.arm_posture_slow,
    weight=-0.1,
    params={
      "command_name": COMMAND_NAME,
      "deadband": 0.5,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*(Shoulder|Elbow).*",)),
    },
  )
  cfg.rewards["feet_too_close"] = RewardTermCfg(
    func=mdp.feet_too_close,
    weight=-1.0,
    params={
      "min_distance": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )

  ##
  # Terminations and curriculum.
  ##

  cfg.terminations["base_too_low"] = TerminationTermCfg(
    func=mdp.root_height_below_minimum, params={"minimum_height": 0.3}
  )
  if FINETUNE:
    twist.rel_heading_envs = 0.0
    cfg.rewards["track_angular_velocity"].weight = 3.0
  if not play and not FINETUNE:
    cfg.curriculum["command_vel"] = CurriculumTermCfg(
      func=mdp.commands_vel,
      params={"command_name": COMMAND_NAME, "velocity_stages": WALK_STAGES},
    )
  else:
    last = WALK_STAGES[-1]
    assert last["lin_vel_x"] and last["lin_vel_y"] and last["ang_vel_z"]
    twist.ranges.lin_vel_x = last["lin_vel_x"]
    twist.ranges.lin_vel_y = last["lin_vel_y"]
    twist.ranges.ang_vel_z = last["ang_vel_z"]

  return cfg


AGILE_STAGES: list[VelocityStage] = [
  *WALK_STAGES,
  {
    "step": 5_000 * _STEPS_PER_ITER,
    "lin_vel_x": (-1.0, 1.7),
    "lin_vel_y": (-0.7, 0.7),
    "ang_vel_z": (-2.0, 2.0),
  },
  {
    "step": 6_000 * _STEPS_PER_ITER,
    "lin_vel_x": (-1.0, 2.0),
    "lin_vel_y": (-0.8, 0.8),
    "ang_vel_z": (-2.5, 2.5),
  },
]
"""The walk's stages, then faster: up to 2 m/s forward, 0.8 m/s sideways and
2.5 rad/s turning, for a match (``policies/DECISION_LAYER_PLAN.md``)."""


def booster_k1_walk_ball_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """An agile walk on exactly the ball skills' interface.

  Unlike ``booster_k1_walk_env_cfg``, it drives all 22 joints (head included)
  and sees the ball through the head camera, as every ball skill does, so the
  student can take it as one more skill and a match can switch walk <-> ball
  skill with no gain change and no missing joints. A resting ball lies 0.5-5 m
  away in any direction; a reward for keeping it in view teaches the head to
  watch it while walking. The command is the twist ``(vx, vy, wz)``: 3 numbers
  where the ball skills have 2, so its actor input is 3 x 79 = 237 numbers
  (3+3+22+22+22+3+4 per step), the ball skills' layout otherwise. Commands
  change every 1.5-5 s, for quick changes of direction.
  """
  cfg = booster_k1_walk_env_cfg(play=play)

  # Scene: plus the ball, which the feet collide with.
  cfg.scene.entities["ball"] = EntityCfg(
    spec_fn=get_ball_spec,
    init_state=EntityCfg.InitialStateCfg(pos=(2.0, 0.0, BALL_RADIUS)),
  )
  cfg.scene.spec_fn = _add_foot_ball_pairs

  # The policy moves the head itself.
  cfg.commands.pop("head", None)
  twist = cfg.commands[COMMAND_NAME]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.resampling_time_range = (1.5, 5.0)
  twist.rel_heading_envs = 0.1

  # Observations: all joints, then the ball, as the ball skills.
  all_joints = SceneEntityCfg("robot")
  actor = cfg.observations["actor"]
  critic = cfg.observations["critic"]
  for group in (actor, critic):
    for term_name in ("joint_pos", "joint_vel"):
      group.terms[term_name].params["asset_cfg"] = all_joints
  actor.terms["ball"] = _ball_camera_term(corrupt=not play, actor=True)
  critic.terms["ball"] = _ball_camera_term(corrupt=False)

  # Actions: all 22 joints.
  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = (".*",)
  joint_pos_action.scale = dict(K1_ACTION_SCALE)

  # Events: a resting ball somewhere around the robot.
  cfg.events.pop("reset_base", None)
  cfg.events = {
    "reset_robot_and_ball": EventTermCfg(
      func=mdp.reset_robot_and_ball,
      mode="reset",
      params={
        "ball_distance_range": (0.5, 5.0),
        "ball_bearing_range": (-3.14159, 3.14159),
        "ball_radius": BALL_RADIUS,
      },
    ),
    **cfg.events,
  }

  # Rewards: the head may look around (loose pose), and is paid for keeping
  # the ball in view.
  head = r".*[Hh]ead.*"
  pose = cfg.rewards["pose"]
  pose.params["asset_cfg"].joint_names = (".*",)
  for key in ("std_standing", "std_walking", "std_running"):
    pose.params[key] = {**pose.params[key], head: 0.6}
  cfg.rewards["dof_pos_limits"].params["asset_cfg"] = all_joints
  cfg.rewards["ball_in_view"] = RewardTermCfg(
    func=mdp.ball_visible_fraction,
    weight=0.3,
    params={
      "camera_cfg": _camera_cfg(),
      "camera_offset": CAMERA_OFFSET,
      "hfov_deg": CAMERA_HFOV_DEG,
      "vfov_deg": CAMERA_VFOV_DEG,
    },
  )

  # Curriculum: the walk's stages, then the agile ones.
  if not play:
    cfg.curriculum["command_vel"] = CurriculumTermCfg(
      func=mdp.commands_vel,
      params={"command_name": COMMAND_NAME, "velocity_stages": AGILE_STAGES},
    )
  else:
    cfg.curriculum.pop("command_vel", None)
    last = AGILE_STAGES[-1]
    assert last["lin_vel_x"] and last["lin_vel_y"] and last["ang_vel_z"]
    twist.ranges.lin_vel_x = last["lin_vel_x"]
    twist.ranges.lin_vel_y = last["lin_vel_y"]
    twist.ranges.ang_vel_z = last["ang_vel_z"]
  return cfg
