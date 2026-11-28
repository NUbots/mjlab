"""Booster K1 dribbling environment.

A port of the dribbling skill from JOGA ("Learning Agile Humanoid Soccer
Skills with Active Vision", Narula, Nguyen, Fey et al., MIT 2026) to the K1.
JOGA trains each soccer skill from scratch with PPO on a task reward in mjlab,
"building on the mjlab base velocity environment" (Appendix B): there is no
reference motion or mocap dataset anywhere in the pipeline. This file starts
from the K1 flat velocity task and applies their recipe:

- Command: a planar ball velocity (Appendix B.1), not a base velocity.
- Observations: proprioception, the command, and the ball as the head camera
  sees it, ``(x, y, z, visible)`` with a field-of-view gate and last-value
  hold. 3-step history for both actor and critic.
- Actions: every joint including the 2-DoF head, so gaze is learned jointly
  with the body under the task reward (their "active vision"; the K1's head
  stands in for their custom neck).
- Rewards: Table V, dribbling column. Curriculum: Table VII. Ball contact:
  Table VIII. PPO: Table IV (see ``rl_cfg.py``).

What is *not* reproduced, because it needs hardware data: the perception
alignment model (replaced by range-proportional noise, their "DR" baseline)
and the WB-UAN actuator residual used for the final sim-to-real finetune.
"""

import math
import os
from dataclasses import fields, replace

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, DcMotorActuatorCfg
from mjlab.asset_zoo.robots import K1_ACTION_SCALE, get_k1_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.dribbling.mdp import BallCommandStage, BallVelocityCommandCfg
from mjlab.tasks.velocity.config.booster_k1.env_cfgs import (
  booster_k1_flat_env_cfg,
)
from mjlab.utils.spec_config import CollisionCfg

COMMAND_NAME = "ball_velocity"

# The ball in the team's NUSim RoboCup scene (radius 78.5 mm, 290 g). The
# 95 mm ball used at first (from the goalkeeper branch) sat high enough on
# the K1 that it learned to kick with its knee.
BALL_RADIUS = 0.0785
BALL_MASS = 0.29

# JOGA Table VIII, ball-ground. Rolling friction is a length in MuJoCo, so
# their turf value (0.02 for a 0.11 m ball) is scaled down for this ball and
# bracketed between carpet (0.007 for a 95 mm ball, measured on the goalkeeper
# branch) and turf.
BALL_FRICTION = (0.75, 0.05, 0.010)
BALL_SOLREF = (0.055, 0.18)
BALL_SOLIMP = (0.85, 0.95, 0.001, 0.5, 2.0)
FOOT_BALL_FRICTION = 0.3
# (time constant, damping ratio). JOGA Table VIII lists a damping ratio of
# 0.14; here that made the contact an over-bouncy spring that added energy: a
# foot block driven level into the ball at 3 m/s launched it at 10.6 m/s
# (3.5x), where a real kick gives roughly 1.3-1.6x foot speed and even a
# perfectly elastic hit caps at 2x. Every kicking policy learned to exploit
# it. 0.35 gives 1.4x (1.25x striking 20 deg down), clear of the cliff
# between 0.14 and 0.25. Changed 2026-11-18; see scripts/dribbling/
# check_strike_physics.py.
FOOT_BALL_SOLREF = (0.02, 0.35)
# For evaluation only: MJLAB_K1_BALL_PHYS=nusim gives the ball NUSim's contacts
# as far as a 5 ms step allows (NUSim mujoco/models/k1/k1_scene_robocup*.xml).
# Ball-floor: NUSim's friction (0.5, 0.005, 0.01), but not its solref (0.02,
# 0.11), which at 5 ms makes a resting ball launch itself (NUSim steps at 1 ms).
# Foot-ball: the ball's friction 0.5 and the robot's default solref (0.001, 1),
# here as stiff as 5 ms allows. "nusim_floor" or "nusim_foot" applies one half.
_BALL_PHYS = os.environ.get("MJLAB_K1_BALL_PHYS", "")
BALL_PHYS_NUSIM = _BALL_PHYS.startswith("nusim")
if _BALL_PHYS in ("nusim", "nusim_floor"):
  BALL_FRICTION = (0.5, 0.005, 0.01)
if _BALL_PHYS in ("nusim", "nusim_foot"):
  FOOT_BALL_FRICTION = 0.5
  FOOT_BALL_SOLREF = (0.01, 1.0)
if os.environ.get("MJLAB_K1_SIM", "") == "nusim":
  BALL_FRICTION = (0.5, 0.005, 0.01)
  BALL_SOLREF = (0.02, 0.11)
  BALL_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)
  FOOT_BALL_FRICTION = 0.5
  FOOT_BALL_SOLREF = (0.002, 1.0)
  BALL_PHYS_NUSIM = True

# Head camera model. The optical frame is taken as the Head_2 body frame
# (x forward) pushed out to the front of the head.
CAMERA_BODY = "Head_2"
CAMERA_OFFSET = (0.06, 0.0, 0.07)
# From the K1 head camera's calibration (2026-11-17): 544 x 448 image,
# fx 205.5, fy 205.3, principal point (254.4, 208.9), near-zero distortion;
# reported field of view 106.2 deg horizontal, 95.0 deg vertical. Modelled as
# a symmetric window; the principal point is off centre, so the true window
# is about 51 deg left / 55 deg right and 46 deg up / 49 deg down.
CAMERA_HFOV_DEG = 106.2
CAMERA_VFOV_DEG = 95.0
HEAD_PITCH_DEFAULT = 0.5

HISTORY_LENGTH = 3

BALL_VELOCITY_STD = 0.4
BALL_ZONE_STD = 0.3

_STEPS_PER_ITER = 24

# JOGA Table VII ramps turn frequency at 10k/14k/18k iterations with 16,384
# envs. With a quarter of the envs per iteration on one GPU the stages are
# kept at the same iteration counts; the speed ramp is ours (the K1 is about
# two thirds the height of a G1 and tops out near 1.5 m/s).
BALL_COMMAND_STAGES: list[BallCommandStage] = [
  {"step": 0, "speed_range": (0.4, 0.9), "resampling_time_range": (7.0, 7.0)},
  {"step": 3_000 * _STEPS_PER_ITER, "speed_range": (0.4, 1.2)},
  {"step": 6_000 * _STEPS_PER_ITER, "speed_range": (0.4, 1.5)},
  {"step": 10_000 * _STEPS_PER_ITER, "resampling_time_range": (5.0, 7.0)},
  {"step": 14_000 * _STEPS_PER_ITER, "resampling_time_range": (3.0, 7.0)},
  {"step": 18_000 * _STEPS_PER_ITER, "resampling_time_range": (2.0, 8.0)},
]

MAX_BALL_SPEED = 1.5
"""Top of the command ramp. A run ramped to 2.0 m/s fell more and more often
past 1.3 m/s and threw its arms overhead for balance."""

_FOOT_REGEX = r".*foot_collision$"
_LEG_REGEX = r".*(shin|knee)_collision$"
_ARM_REGEX = r".*(hand|upper_arm)_collision$"
_TRUNK_REGEX = r".*(torso|pelvis|hip|thigh)_collision$"

# Collision groups, by contype / conaffinity bit:
# - Feet (1 / 1): the ground, each other and the ball, as in the velocity task.
# - Shins and knees (2 / 0): the ball only, via the ball's conaffinity, so the
#   ball cannot pass through a leg but the legs add no ground contacts.
# - Arms (4 / 0) against torso, pelvis, hips and thighs (0 / 4): each other
#   only, so the arms cannot swing through the body. The shoulder geoms sit
#   against the torso by construction and are left out.
DRIBBLE_COLLISION = CollisionCfg(
  geom_names_expr=(_FOOT_REGEX, _LEG_REGEX, _ARM_REGEX, _TRUNK_REGEX),
  contype={_FOOT_REGEX: 1, _LEG_REGEX: 2, _ARM_REGEX: 4, _TRUNK_REGEX: 0},
  conaffinity={_FOOT_REGEX: 1, _LEG_REGEX: 0, _ARM_REGEX: 0, _TRUNK_REGEX: 4},
  condim=3,
  priority={_FOOT_REGEX: 1, _LEG_REGEX: 0, _ARM_REGEX: 0, _TRUNK_REGEX: 0},
  friction={
    _FOOT_REGEX: (1.0,),
    _LEG_REGEX: (0.6,),
    _ARM_REGEX: (0.6,),
    _TRUNK_REGEX: (0.6,),
  },
)


def get_ball_spec() -> mujoco.MjSpec:
  """A football: a sphere on a free joint with rolling resistance."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball", pos=(0.0, 0.0, BALL_RADIUS))
  body.add_freejoint(name="ball_joint")
  body.add_geom(
    name="ball_geom",
    type=mujoco.mjtGeom.mjGEOM_SPHERE,
    size=(BALL_RADIUS, 0.0, 0.0),
    mass=BALL_MASS,
    rgba=(0.95, 0.55, 0.1, 1.0),
    contype=1,
    conaffinity=3,
    # condim 6 so torsional and rolling friction apply.
    condim=6,
    # The ball takes contact priority, so its parameters are not mixed with
    # the ground's or a leg's (JOGA Appendix D.3).
    priority=2,
    friction=BALL_FRICTION,
    solref=BALL_SOLREF,
    solimp=BALL_SOLIMP,
  )
  return spec


# Motor torque-speed limits, from Booster's Isaac Lab training repo
# (booster_train, actuator.py): full torque up to the knee-point speed, then
# falling linearly to zero at the motor's speed limit. (speed limit, knee
# point) in rad/s, by actuator group. The head's knee point there is above
# its speed limit, i.e. full torque until the limit.
TORQUE_SPEED: dict[str, tuple[float, float]] = {
  "Hip_Pitch": (14.66, 1.88),
  "Hip_Roll": (12.57, 2.62),
  "Hip_Yaw": (17.59, 7.85),
  "Knee": (12.57, 2.09),
  "Ankle": (17.59, 7.85),
  "Shoulder": (33.51, 5.24),
  "Head": (7.85, 7.77),
}
# On by default. MJLAB_K1_TORQUE_SPEED=0 gives the motors full torque at any
# speed, which is what every policy up to 2026-11-16 was trained with (the
# dribble v4 and kick v3 policies test the same with the curve on).
# For evaluation: MJLAB_K1_SIM=nusim steps the physics as NUSim does (1 ms,
# mujoco/models/k1/K1_22dof.xml and k1_scene_robocup*.xml): plain PD with no
# torque-speed curve, the robot's stiff default contacts (solref (0.001, 1),
# held at 2 ms) and NUSim's ball, with its floor bounce, which only a 1 ms step
# keeps stable. The same 50 Hz policy; actuator delays kept in seconds.
SIM_NUSIM = os.environ.get("MJLAB_K1_SIM", "") == "nusim"
# A whole-body actuator network fitted to recorded motion (after JOGA's WB-UAN;
# scripts/dribbling/dyn/fit_uan.py, export_uan.py) corrects every joint target.
# It was fitted at a 15 ms actuator delay, so unless MJLAB_K1_DELAY_LAG says
# otherwise the delay is randomized only around that (10-20 ms).
UAN_PATH = os.environ.get("MJLAB_K1_UAN", "")
# Actor proprioception delayed by "min,max" policy steps (20 ms each), as NUbots
# hands the policy a sensor sample about 17 ms old (2026-11-28 NUSim recording).
OBS_LAG = os.environ.get("MJLAB_K1_OBS_LAG", "")
if UAN_PATH and not os.environ.get("MJLAB_K1_DELAY_LAG"):
  os.environ["MJLAB_K1_DELAY_LAG"] = "2,4"
USE_TORQUE_SPEED = os.environ.get("MJLAB_K1_TORQUE_SPEED", "1") == "1" and not SIM_NUSIM


# PD gains (kp, kd) by actuator group, from the booster_mjlab walk that runs on
# the real K1 (its ONNX metadata). The gains this repo's K1 had before, legs
# kp about 18-60, did not transfer to the robot; every ball skill up to
# 2026-11-19 was trained on them and falls at these. Default pose and action
# scale are left as they were, so a policy's output keeps its meaning and the
# old policies can be fine-tuned rather than retrained.
REAL_ROBOT_GAINS: dict[str, tuple[float, float]] = {
  "Hip_Pitch": (80.0, 4.0),
  "Hip_Roll": (80.0, 4.0),
  "Hip_Yaw": (80.0, 4.0),
  "Knee": (80.0, 4.0),
  "Ankle": (50.0, 2.0),
  "Shoulder": (10.0, 1.0),
  "Head": (4.0, 0.25),
}
# MJLAB_K1_LOW_GAINS=1 restores the old gains, to evaluate the archived
# policies (~/k1_policy_archive/2026-11-19_low_gains).
USE_REAL_GAINS = os.environ.get("MJLAB_K1_LOW_GAINS", "0") != "1"
# For fine-tuning a low-gain policy: ramp the gains from the old set to the real
# set over this many iterations from the start of the run (0 = no ramp).
GAIN_RAMP_ITERS = int(os.environ.get("MJLAB_K1_GAIN_RAMP_ITERS", "0"))


def _gain_group(exprs: tuple[str, ...]) -> str:
  return next(k for k in REAL_ROBOT_GAINS if any(k.lower() in e.lower() for e in exprs))


def _with_real_gains(robot_cfg: EntityCfg) -> dict[str, tuple[float, float]]:
  """Give every actuator the real-robot gains; return old/new ratios by group."""
  assert robot_cfg.articulation is not None
  actuators = []
  ratios: dict[str, tuple[float, float]] = {}
  for act in robot_cfg.articulation.actuators:
    assert isinstance(act, BuiltinPositionActuatorCfg)
    group = _gain_group(act.target_names_expr)
    kp, kd = REAL_ROBOT_GAINS[group]
    assert act.stiffness is not None and act.damping is not None
    ratios[group] = (act.stiffness / kp, act.damping / kd)
    actuators.append(replace(act, stiffness=kp, damping=kd))
  robot_cfg.articulation = replace(robot_cfg.articulation, actuators=tuple(actuators))
  return ratios


CURVED_COMMANDS = os.environ.get("MJLAB_K1_DRIBBLE_CURVES", "0") == "1"
SPRINT_COMMANDS = os.environ.get("MJLAB_K1_DRIBBLE_SPRINT", "0") == "1"
# Tight curves (0.3-0.8 m radius) for half the turning commands, and more of
# the commands turning. Off unless MJLAB_K1_DRIBBLE_TIGHT=1 (needs CURVES too).
TIGHT_TURNS = os.environ.get("MJLAB_K1_DRIBBLE_TIGHT", "0") == "1"
# Arms kept down at low ball speeds (shoulders and elbows, fading out by
# 1.0 m/s). Off unless MJLAB_K1_DRIBBLE_ARMS_LOW is set: "1" for weight -0.5,
# deadband 0.3 rad (made v11 collapse), or "<weight>,<deadband>".
# Sole-roll dribbling (the ball rolled along under the sole, from on top of it),
# slowly. Off unless MJLAB_K1_DRIBBLE_SOLE=1. Requested 2026-11-21.
SOLE_ROLL = os.environ.get("MJLAB_K1_DRIBBLE_SOLE", "0") == "1"
# Ball-control shaping after MESSI (2026): ball_velocity_match paid only while
# the ball is near (so a lost ball rolling at the command pays nothing), and
# sideways drift of the ball out of the zone costing more than fore-aft drift.
# Off unless MJLAB_K1_DRIBBLE_GATED=1, so resumed runs keep their rewards.
GATED_BALL_REWARDS = os.environ.get("MJLAB_K1_DRIBBLE_GATED", "0") == "1"
# The ball input as NUbots builds it from Yolo: late, sparse, noisy, with misses
# (mdp.ball_camera_yolo_observation). Applies to the actor, in training and play.
YOLO_CAMERA = os.environ.get("MJLAB_K1_YOLO_CAMERA", "0") == "1"
# Yolo input profile. "nusim": as measured for NUSim's Yolo with its camera mount
# right (2026-11-28, scripts/dribbling/pam): 50-100 ms late, 10.7 Hz, errors of
# about 1 cm, found every time under 1 m, 92% to 1.5 m, 40% to 2.5 m, never past.
# "nusim_robot": the same, but as late as the robot's measured 137-180 ms too.
YOLO_PROFILE = os.environ.get("MJLAB_K1_YOLO_PROFILE", "")
_YOLO_PROFILES: dict[str, dict] = {
  "nusim": {
    "latency_steps": (3, 5),
    "period_steps": (4, 6),
    "miss_prob": (0.0, 0.03),
    "bias_std": 0.005,
    "noise_std_base": 0.005,
    "noise_std_per_m": 0.005,
    "edge_miss_prob": 0.2,
    "blind_rate_hz": 0.0,
    "range_detect": ((0.0, 1.0), (1.0, 1.0), (1.5, 0.9), (2.0, 0.4), (2.5, 0.0)),
  },
}
_YOLO_PROFILES["nusim_robot"] = {**_YOLO_PROFILES["nusim"], "latency_steps": (3, 9)}
# Randomize the ball's contacts with the feet and the floor over a range that takes
# in NUSim's (mdp.randomize_ball_contacts), and widen the ball's spin friction.
BALL_CONTACT_DR = os.environ.get("MJLAB_K1_BALL_DR", "0") == "1"
# A ball further than this (m) ends the episode as a failure, not a time-out, so
# losing it costs the reward still to come. Unset: 3 m, as a time-out. With the
# Yolo-like input the ball got away on 20% of 9 s curves (2% straight).
_LOSE_M = os.environ.get("MJLAB_K1_DRIBBLE_LOSE_M", "")
BALL_ZONE_LATERAL_STD = 0.15
_ARMS_LOW = os.environ.get("MJLAB_K1_DRIBBLE_ARMS_LOW", "0")
ARMS_LOW = _ARMS_LOW != "0"
ARMS_LOW_WEIGHT, ARMS_LOW_DEADBAND = (
  (-0.5, 0.3) if _ARMS_LOW in ("0", "1") else map(float, _ARMS_LOW.split(","))
)


def _with_torque_speed(robot_cfg: EntityCfg) -> None:
  """Swap the K1's position actuators for PD actuators with a torque-speed curve.

  Same gains, torque limits, armature and delay. Without this the simulated
  motors deliver full torque at any speed, and policies learn motions (a
  21 rad/s arm whip, a kick at 9 rad/s knee speed) the real motors cannot make.
  """
  assert robot_cfg.articulation is not None
  actuators = []
  for act in robot_cfg.articulation.actuators:
    assert isinstance(act, BuiltinPositionActuatorCfg)
    key = next(
      k
      for k in TORQUE_SPEED
      if any(k.lower() in expr.lower() for expr in act.target_names_expr)
    )
    v_max, v_knee = TORQUE_SPEED[key]
    # mjlab's DC-motor curve is a straight line from a stall torque at rest to
    # zero at v_max, capped at effort_limit. Choosing the stall torque so the
    # line passes through (v_knee, effort_limit) gives Booster's curve.
    effort_limit = act.effort_limit
    assert effort_limit is not None
    stall = effort_limit * v_max / (v_max - v_knee)
    actuators.append(
      DcMotorActuatorCfg(
        target_names_expr=act.target_names_expr,
        stiffness=act.stiffness,
        damping=act.damping,
        effort_limit=effort_limit,
        saturation_effort=stall,
        velocity_limit=v_max,
        armature=act.armature,
        delay_min_lag=act.delay_min_lag,
        delay_max_lag=act.delay_max_lag,
      )
    )
  robot_cfg.articulation = replace(robot_cfg.articulation, actuators=tuple(actuators))


def _add_foot_ball_pairs(spec: mujoco.MjSpec) -> None:
  """Explicit foot-ball pairs with lower sliding friction.

  JOGA Appendix D.3: with the ball's own (ground) friction a stepped-on ball
  grips the sole; lowering it lets the ball roll out from under the foot as
  it does on hardware.
  """
  for side in ("left", "right"):
    spec.add_pair(
      name=f"{side}_foot_ball",
      geomname1=f"robot/{side}_foot_collision",
      geomname2="ball/ball_geom",
      condim=3,
      friction=(FOOT_BALL_FRICTION, FOOT_BALL_FRICTION, 0.005, 1e-4, 1e-4),
      solref=FOOT_BALL_SOLREF,
    )


def _camera_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", body_names=(CAMERA_BODY,))


def _ball_camera_term(corrupt: bool, actor: bool = False) -> ObservationTermCfg:
  """The ball camera input. With MJLAB_K1_YOLO_CAMERA=1 the actor's (in play too,
  so the checks measure it) is the Yolo pipeline model; the critic's stays exact."""
  if YOLO_CAMERA and actor:
    return ObservationTermCfg(
      func=mdp.ball_camera_yolo_observation,
      params={
        "camera_cfg": _camera_cfg(),
        "camera_offset": CAMERA_OFFSET,
        "hfov_deg": CAMERA_HFOV_DEG,
        "vfov_deg": CAMERA_VFOV_DEG,
        **_YOLO_PROFILES.get(YOLO_PROFILE, {}),
      },
    )
  return ObservationTermCfg(
    func=mdp.ball_camera_observation,
    params={
      "camera_cfg": _camera_cfg(),
      "camera_offset": CAMERA_OFFSET,
      "hfov_deg": CAMERA_HFOV_DEG,
      "vfov_deg": CAMERA_VFOV_DEG,
      "corrupt": corrupt,
    },
    # Detection latency of 0-2 policy steps (JOGA Table VI).
    delay_min_lag=0,
    delay_max_lag=2 if corrupt else 0,
  )


def k1_ball_skill_robot_cfg() -> tuple[EntityCfg, dict[str, tuple[float, float]]]:
  """The K1 as every ball skill (and the walk) trains it.

  Ball-skill collision set, the real robot's PD gains (unless
  MJLAB_K1_LOW_GAINS=1), motor torque-speed limits and the head pitched down.
  Returns the robot and the gain ratios the gain-ramp curriculum starts from.
  """
  robot_cfg = get_k1_robot_cfg()
  robot_cfg.collisions = (
    (replace(DRIBBLE_COLLISION, solref=(0.002, 1.0)),)
    if SIM_NUSIM
    else (DRIBBLE_COLLISION,)
  )
  gain_ratios = _with_real_gains(robot_cfg) if USE_REAL_GAINS else {}
  if USE_TORQUE_SPEED:
    _with_torque_speed(robot_cfg)
  lag = os.environ.get("MJLAB_K1_DELAY_LAG", "")
  if lag:
    # For evaluation: actuator command delay, "min,max" in 5 ms physics steps
    # (default 2,8: 10-40 ms).
    lo, hi = (int(v) for v in lag.split(","))
    assert robot_cfg.articulation is not None
    robot_cfg.articulation = replace(
      robot_cfg.articulation,
      actuators=tuple(
        replace(a, delay_min_lag=lo, delay_max_lag=hi)
        for a in robot_cfg.articulation.actuators
      ),
    )
  if SIM_NUSIM:
    assert robot_cfg.articulation is not None
    k = round(0.005 / 0.001)
    robot_cfg.articulation = replace(
      robot_cfg.articulation,
      actuators=tuple(
        replace(a, delay_min_lag=a.delay_min_lag * k, delay_max_lag=a.delay_max_lag * k)
        for a in robot_cfg.articulation.actuators
      ),
    )
  # Default gaze tilted down at the pitch. With the head level, a ball within
  # a metre of the feet sits below the camera's view, and the policy would
  # start every episode blind. Action zero and the pose reward both centre
  # on this pose.
  robot_cfg.init_state = replace(
    robot_cfg.init_state,
    joint_pos={
      **(robot_cfg.init_state.joint_pos or {}),
      "Head_pitch": HEAD_PITCH_DEFAULT,
    },
  )
  return robot_cfg, gain_ratios


def booster_k1_dribble_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 flat-ground dribbling configuration."""
  cfg = booster_k1_flat_env_cfg(play=play)

  ##
  # Scene: robot with leg-ball collisions, plus the ball.
  ##

  robot_cfg, gain_ratios = k1_ball_skill_robot_cfg()
  cfg.scene.entities = {
    "robot": robot_cfg,
    "ball": EntityCfg(
      spec_fn=get_ball_spec,
      init_state=EntityCfg.InitialStateCfg(pos=(0.6, 0.0, BALL_RADIUS)),
    ),
  }
  cfg.scene.spec_fn = _add_foot_ball_pairs
  cfg.sim.njmax = 500
  if SIM_NUSIM:
    cfg.sim.mujoco.timestep = 0.001
    cfg.sim.mujoco.impratio = 10.0
    cfg.decimation = 20

  # Every robot-robot contact (arm on body, foot on foot), for the penalty.
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  # Shins and knees on the ball, and each foot on the ball. The substep
  # history catches a touch that starts and ends between control steps.
  leg_ball = ContactSensorCfg(
    name="leg_ball_contact",
    primary=ContactMatch(
      mode="geom", pattern=r".*(shin|knee)_collision$", entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="ball", entity="ball"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=cfg.decimation,
  )
  foot_ball = tuple(
    ContactSensorCfg(
      name=f"{side}_foot_ball_contact",
      primary=ContactMatch(
        mode="geom", pattern=rf".*{side}_foot_collision$", entity="robot"
      ),
      secondary=ContactMatch(mode="body", pattern="ball", entity="ball"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      history_length=cfg.decimation,
    )
    for side in ("left", "right")
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    self_collision,
    leg_ball,
    *foot_ball,
  )

  ##
  # Command.
  ##

  cfg.commands = {
    COMMAND_NAME: BallVelocityCommandCfg(
      resampling_time_range=(7.0, 7.0),
      speed_range=(0.4, 0.9),
      # Episodes open with a command within +/-60 deg of the robot's heading;
      # every later command is uniform over the circle.
      initial_heading_range=(-math.pi / 3, math.pi / 3),
      rel_standing_envs=0.05,
      debug_vis=True,
      dribble_leg_sensor="leg_ball_contact",
      dribble_foot_sensors=("left_foot_ball_contact", "right_foot_ball_contact"),
      ground_contact_sensor="feet_ground_contact",
      # Curved dribbling, off unless MJLAB_K1_DRIBBLE_CURVES=1. At 0.6 m/s a
      # rate of 1.2 rad/s is a 0.5 m radius turn.
      rel_turning_envs=(0.65 if TIGHT_TURNS else 0.5) if CURVED_COMMANDS else 0.0,
      turn_rate_range=(-1.2, 1.2),
      rel_tight_turns=0.5 if TIGHT_TURNS else 0.0,
      # Fast straight dribbling, off unless MJLAB_K1_DRIBBLE_SPRINT=1.
      rel_sprint_envs=0.3 if SPRINT_COMMANDS else 0.0,
      sprint_speed_range=(1.2, 1.8),
    )
  }

  ##
  # Observations.
  ##

  all_joints = SceneEntityCfg("robot")
  cfg.observations.pop("history", None)
  actor = cfg.observations["actor"]
  critic = cfg.observations["critic"]
  for group in (actor, critic):
    # The policy drives the head, so it observes it too.
    for term_name in ("joint_pos", "joint_vel"):
      group.terms[term_name].params["asset_cfg"] = all_joints
    group.terms["command"] = ObservationTermCfg(
      func=mdp.ball_command_b, params={"command_name": COMMAND_NAME}
    )
    group.history_length = HISTORY_LENGTH
  if OBS_LAG:
    # The robot's own sensing as NUbots delivers it: a sample some policy steps
    # old, now and then the same one twice.
    lo, hi = (int(v) for v in OBS_LAG.split(","))
    for term_name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
      term = actor.terms[term_name]
      term.delay_min_lag, term.delay_max_lag = lo, hi
      term.delay_hold_prob = 0.05
    group.flatten_history_dim = True
  actor.terms["ball"] = _ball_camera_term(corrupt=True, actor=True)
  critic.terms["ball"] = _ball_camera_term(corrupt=False)
  critic.terms["ball_pos"] = ObservationTermCfg(func=mdp.ball_pos_yaw_frame)
  critic.terms["ball_vel"] = ObservationTermCfg(func=mdp.ball_vel_yaw_frame)

  ##
  # Actions: all 22 joints, head included.
  ##

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.actuator_names = (".*",)
  joint_pos_action.scale = dict(K1_ACTION_SCALE)
  if UAN_PATH:
    # Targets corrected by the fitted actuator network (mdp.UanJointPositionAction).
    cfg.actions["joint_pos"] = mdp.UanJointPositionActionCfg(
      **{f.name: getattr(joint_pos_action, f.name) for f in fields(joint_pos_action)},
      uan_path=UAN_PATH,
    )

  ##
  # Events.
  ##

  cfg.events.pop("reset_base", None)
  cfg.events.pop("command_drop", None)
  cfg.events = {
    "reset_robot_and_ball": EventTermCfg(
      func=mdp.reset_robot_and_ball,
      mode="reset",
      params={
        "ball_distance_range": (0.4, 1.0),
        "ball_bearing_range": (-0.4, 0.4),
        "ball_radius": BALL_RADIUS,
      },
    ),
    **cfg.events,
  }
  cfg.events["reset_robot_joints"].params["asset_cfg"] = SceneEntityCfg(
    "robot", joint_names=(".*",)
  )
  # JOGA Table VIII.
  cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
  if SIM_NUSIM:
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
  cfg.events["ball_friction"] = EventTermCfg(
    mode="reset",
    func=dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("ball", geom_names=("ball_geom",)),
      "operation": "abs",
      "axes": [0, 1, 2],
      "ranges": {0: (0.5, 0.9), 1: (0.01, 0.1), 2: (0.006, 0.0165)},
    },
  )
  if BALL_CONTACT_DR:
    cfg.events["ball_friction"].params["ranges"] = {
      0: (0.45, 0.9),
      1: (0.003, 0.1),
      2: (0.006, 0.0165),
    }
    cfg.events["ball_contacts"] = EventTermCfg(
      mode="reset", func=mdp.randomize_ball_contacts
    )
  if BALL_PHYS_NUSIM:
    cfg.events.pop("ball_friction")
    cfg.events.pop("ball_contacts", None)

  ##
  # Rewards (JOGA Table V, dribbling column).
  ##

  for name in (
    "track_linear_velocity",
    "track_angular_velocity",
    "track_linear_velocity_attainment",
    "track_angular_velocity_attainment",
    "air_time",
    "gait_phase_regularity",
    "foot_flat",
    "feet_distance",
    "action_acc_l2",
  ):
    cfg.rewards.pop(name, None)
  for term in cfg.rewards.values():
    if term.params.get("command_name") is not None:
      term.params["command_name"] = COMMAND_NAME

  cfg.rewards["ball_in_zone"] = RewardTermCfg(
    func=mdp.ball_in_zone,
    weight=1.5,
    # JOGA's kernel is 1 m wide. With it the second run parked 0.42 m from
    # the ball at 97% of this term and never made contact, so never found the
    # ball-velocity rewards. At 0.3 m, stopping short costs a quarter of it.
    params={
      "zone": (0.25, 0.0),
      "std": BALL_ZONE_STD,
      "lateral_std": BALL_ZONE_LATERAL_STD if GATED_BALL_REWARDS else None,
    },
  )
  cfg.rewards["ball_velocity_match"] = RewardTermCfg(
    func=mdp.ball_velocity_match,
    weight=2.0,
    # JOGA's kernel has std 1 m/s, sized for G1 commands of 1.5-2.5 m/s. At K1
    # speeds a ball left standing still scored ~72% of this term, and the
    # first run converged on standing beside the ball. Scaled to K1 commands,
    # a resting ball earns under 10% at the mean command speed.
    params={
      "command_name": COMMAND_NAME,
      "std": BALL_VELOCITY_STD,
      "near_base": 0.4 if GATED_BALL_REWARDS else None,
    },
  )
  cfg.rewards["ball_velocity_along_command"] = RewardTermCfg(
    func=mdp.ball_velocity_along_command,
    weight=1.5,
    # Pays up to the sprint speeds when they are being trained.
    params={
      "command_name": COMMAND_NAME,
      "max_speed": 1.8 if SPRINT_COMMANDS else MAX_BALL_SPEED,
    },
  )
  cfg.rewards["face_ball"] = RewardTermCfg(func=mdp.face_ball, weight=1.0)
  # Our addition, not in JOGA; see the term's docstring. Runs 1-3 all ended
  # standing beside a motionless ball.
  cfg.rewards["drive_ball_along_command"] = RewardTermCfg(
    func=mdp.drive_ball_along_command,
    weight=1.5,
    params={"command_name": COMMAND_NAME},
  )

  cfg.rewards["upright"].weight = 1.0
  pose = cfg.rewards["pose"]
  pose.weight = 1.0
  pose.params["asset_cfg"].joint_names = (".*",)
  # The head is left free to look around at every speed.
  head = r".*[Hh]ead.*"
  body = r".*(Hip|Knee|Ankle|Shoulder|Elbow).*"
  pose.params["std_standing"] = {body: 0.05, head: 0.6}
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
    head: 0.6,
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
    head: 0.6,
  }
  pose.params["walking_threshold"] = 0.05
  pose.params["running_threshold"] = 0.8

  cfg.rewards["dof_pos_limits"].params["asset_cfg"] = SceneEntityCfg("robot")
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
  if ARMS_LOW:
    cfg.rewards["arm_posture_slow"] = RewardTermCfg(
      func=mdp.arm_posture_slow,
      weight=ARMS_LOW_WEIGHT,
      params={
        "command_name": COMMAND_NAME,
        "deadband": ARMS_LOW_DEADBAND,
        "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*(Shoulder|Elbow).*",)),
      },
    )
  # Requested 2026-11-16: at low speed, touch the ball at least every second
  # step; at speed it may be pushed ahead and chased.
  cfg.rewards["touch_cadence"] = RewardTermCfg(
    func=mdp.touch_cadence, weight=-0.5, params={"command_name": COMMAND_NAME}
  )
  cfg.rewards["feet_too_close"] = RewardTermCfg(
    func=mdp.feet_too_close,
    weight=-1.0,
    params={
      "min_distance": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )

  if SOLE_ROLL:
    cfg.rewards["sole_on_ball"] = RewardTermCfg(
      func=mdp.sole_on_ball,
      weight=2.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      },
    )
    cfg.rewards["sole_near_ball_top"] = RewardTermCfg(
      func=mdp.sole_near_ball_top,
      weight=1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
      },
    )
    # Touching every second step is what a sole roll does anyway; the cadence
    # term's footstep count would fight a foot resting on the ball.
    cfg.rewards.pop("touch_cadence", None)

  ##
  # Terminations, curriculum, metrics.
  ##

  cfg.terminations["ball_out_of_reach"] = TerminationTermCfg(
    func=mdp.ball_out_of_reach,
    params={"max_distance": float(_LOSE_M) if _LOSE_M else 3.0},
    time_out=not _LOSE_M,
  )
  cfg.terminations["base_too_low"] = TerminationTermCfg(
    func=mdp.root_height_below_minimum, params={"minimum_height": 0.3}
  )

  cfg.curriculum.pop("command_vel", None)
  if SOLE_ROLL:
    command = cfg.commands[COMMAND_NAME]
    assert isinstance(command, BallVelocityCommandCfg)
    command.speed_range = (0.15, 0.45)
    command.rel_sprint_envs = 0.0
    command.rel_tight_turns = 0.0
    command.turn_rate_range = (-0.6, 0.6)
    command.resampling_time_range = (4.0, 8.0)
  if not play and not SOLE_ROLL:
    cfg.curriculum["ball_command"] = CurriculumTermCfg(
      func=mdp.ball_command_stages,
      params={"command_name": COMMAND_NAME, "stages": BALL_COMMAND_STAGES},
    )
    if GAIN_RAMP_ITERS > 0 and gain_ratios:
      cfg.curriculum["gain_ramp"] = CurriculumTermCfg(
        func=mdp.pd_gain_ramp,
        params={
          "start_ratios": gain_ratios,
          "ramp_steps": GAIN_RAMP_ITERS * 24,
        },
      )

  cfg.metrics["ball_visible"] = MetricsTermCfg(
    func=mdp.ball_visible_fraction,
    params={
      "camera_cfg": _camera_cfg(),
      "camera_offset": CAMERA_OFFSET,
      "hfov_deg": CAMERA_HFOV_DEG,
      "vfov_deg": CAMERA_VFOV_DEG,
    },
  )

  if play:
    actor.terms["ball"] = _ball_camera_term(corrupt=False, actor=True)
    command = cfg.commands[COMMAND_NAME]
    assert isinstance(command, BallVelocityCommandCfg)
    command.speed_range = (0.15, 0.45) if SOLE_ROLL else (0.5, MAX_BALL_SPEED)
    command.resampling_time_range = (4.0, 7.0)
    command.rel_standing_envs = 0.0
    cfg.terminations.pop("ball_out_of_reach", None)

  return cfg


# Hand-over starts for the dribble task, off unless MJLAB_K1_DRIBBLE_BANK names a
# state bank (``collect_handover_bank.py`` / ``merge_state_banks.py``): half the
# training episodes then start where the receive or the first touch hands over.
DRIBBLE_HANDOVER_BANK = os.environ.get("MJLAB_K1_DRIBBLE_BANK", "")


def booster_k1_dribble_task_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The dribble task: the shared dribble config plus optional hand-over starts."""
  cfg = booster_k1_dribble_env_cfg(play=play)
  if DRIBBLE_HANDOVER_BANK and not play:
    cfg.events["reset_from_state_bank"] = EventTermCfg(
      func=mdp.reset_from_state_bank,
      mode="reset",
      params={"bank_path": DRIBBLE_HANDOVER_BANK, "fraction": 0.5},
    )
  return cfg
