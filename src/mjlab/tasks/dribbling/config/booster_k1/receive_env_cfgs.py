"""Booster K1 pass-receiving environment.

The receive skill from JOGA (Table V, receive column; Table VII), built on the
K1 dribbling environment so it shares the scene, the action space and the
actor observation layout with the dribble and the kick.

The robot starts standing. A ground pass is rolled at it and the task is to
bring the ball to rest just in front of it with the feet. The commanded ball
velocity is zero throughout.

Differences from JOGA, all for the K1 or at the user's request:

- Only the inside of the foot counts as a side-of-foot touch (JOGA accepts
  either side). Its "near foot" term, which pays for using the foot on the
  ball's side and so favours the outside, is left out.
- Distances, speeds and the pelvis-height floor are scaled to the K1.
- A shin or knee touch cuts the trap rewards until a foot touches the ball
  again, as in the dribble, on top of JOGA's leg-ball penalty.
- Arm joint speed above ``ARM_MAX_SPEED`` is penalised, as in the kick.
- The schedule is compressed from JOGA's 20,000+ iterations to 12,000.
"""

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_vel_l2
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.dribbling.config.booster_k1.env_cfgs import (
  BALL_RADIUS,
  CAMERA_BODY,
  CAMERA_HFOV_DEG,
  CAMERA_OFFSET,
  CAMERA_VFOV_DEG,
  COMMAND_NAME,
  booster_k1_dribble_env_cfg,
)
from mjlab.tasks.dribbling.config.booster_k1.kick_env_cfgs import ARM_MAX_SPEED
from mjlab.tasks.dribbling.mdp import ReceiveCommandCfg, ReceiveStage

_STEPS_PER_ITER = 24
_DEG = math.pi / 180.0
# 12 s since the long passes (was 7 s): an 8 m pass takes about 2-3 s to arrive.
EPISODE_LENGTH_S = 12.0
LONG_PASS_MAX_M = 8.0
# The robot treats the ball as in play (and is no longer paid to stand still)
# within this distance; it covers the longest pass so it can move to intercept.
ENGAGE_DISTANCE_M = LONG_PASS_MAX_M + 1.0
# Ball detection range for the receiving skills. 5 m elsewhere. An assumption
# about the real detector, to be checked; noise still grows with distance.
RECEIVE_CAMERA_RANGE_M = 9.0
# The fine-tuned dribble stands at 0.49 m; its knee-dribbling crouch was 0.39.
PELVIS_MIN_HEIGHT = 0.45

# Passes come from no wider than this either side of the robot's heading:
# 5 deg inside the camera's horizontal half field of view (CAMERA_HFOV_DEG / 2).
PASS_MAX_BEARING_DEG = CAMERA_HFOV_DEG / 2 - 5.0

RECEIVE_STAGES: list[ReceiveStage] = [
  {
    "step": 0,
    "distance_range": (1.5, 2.5),
    "bearing_range": (-20 * _DEG, 20 * _DEG),
    "offset_range": (-0.10, 0.10),
    "arrival_speed_range": (1.0, 2.0),
    "settle_time": 0.5,
    "side_threshold": 0.0,
  },
  {"step": 2_500 * _STEPS_PER_ITER, "side_threshold": 0.35},
  {
    "step": 4_000 * _STEPS_PER_ITER,
    "distance_range": (1.5, 3.0),
    "bearing_range": (-30 * _DEG, 30 * _DEG),
    "offset_range": (-0.25, 0.25),
    "arrival_speed_range": (1.5, 2.5),
    "settle_time": 1.0,
  },
  {"step": 5_000 * _STEPS_PER_ITER, "side_threshold": 0.55},
  {
    "step": 7_000 * _STEPS_PER_ITER,
    "distance_range": (1.5, 3.5),
    "bearing_range": (-40 * _DEG, 40 * _DEG),
    "offset_range": (-0.35, 0.35),
    "arrival_speed_range": (1.5, 3.0),
    "settle_time": 1.5,
  },
  {"step": 7_500 * _STEPS_PER_ITER, "side_threshold": 0.70},
  {
    "step": 10_000 * _STEPS_PER_ITER,
    "distance_range": (1.8, 4.0),
    # 5 deg inside the camera's 90 deg horizontal field of view.
    "bearing_range": (-PASS_MAX_BEARING_DEG * _DEG, PASS_MAX_BEARING_DEG * _DEG),
    "offset_range": (-0.45, 0.45),
    "arrival_speed_range": (2.0, 3.5),
    "settle_time": 2.0,
  },
  # Long passes, added 2026-11-19: up to 8 m, missing the robot by up to the
  # same angle as the 4 m passes above (0.45 m at 4 m, about 6.4 deg), so the
  # ball can land about 0.9 m to the side and the robot has to walk to it.
  {
    "step": 13_000 * _STEPS_PER_ITER,
    "distance_range": (1.8, LONG_PASS_MAX_M),
    "offset_angle": math.atan(0.45 / 4.0),
  },
]
# What the viewer shows: the third stage.
_PLAY_STAGE = {**RECEIVE_STAGES[0], **RECEIVE_STAGES[2], "side_threshold": 0.55}


def booster_k1_receive_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 pass-receiving configuration."""
  cfg = booster_k1_dribble_env_cfg(play=play)
  cfg.episode_length_s = EPISODE_LENGTH_S
  cfg.terminations.pop("ball_out_of_reach", None)
  stage = _PLAY_STAGE if play else RECEIVE_STAGES[0]

  cfg.commands = {
    COMMAND_NAME: ReceiveCommandCfg(
      resampling_time_range=(1.0e6, 1.0e6),
      debug_vis=True,
      ball_radius=BALL_RADIUS,
      settle_time=stage["settle_time"],
      side_threshold=stage["side_threshold"],
      dribble_leg_sensor="leg_ball_contact",
      dribble_foot_sensors=("left_foot_ball_contact", "right_foot_ball_contact"),
      engage_distance=ENGAGE_DISTANCE_M,
      visible_params={
        "camera_cfg": SceneEntityCfg("robot", body_names=(CAMERA_BODY,)),
        "camera_offset": CAMERA_OFFSET,
        "hfov_deg": CAMERA_HFOV_DEG,
        "vfov_deg": CAMERA_VFOV_DEG,
        "max_range": RECEIVE_CAMERA_RANGE_M,
      },
    )
  }
  for group in cfg.observations.values():
    if "ball" in group.terms:
      group.terms["ball"].params["max_range"] = RECEIVE_CAMERA_RANGE_M
  cfg.metrics["ball_visible"].params["max_range"] = RECEIVE_CAMERA_RANGE_M

  cfg.events["launch_pass"] = EventTermCfg(
    func=mdp.launch_pass,
    mode="reset",
    params={
      "distance_range": stage["distance_range"],
      "bearing_range": stage["bearing_range"],
      "offset_range": stage["offset_range"],
      "arrival_speed_range": stage["arrival_speed_range"],
      "ball_radius": BALL_RADIUS,
    },
  )

  ##
  # Rewards (JOGA Table V, receive column).
  ##

  for name in (
    "ball_in_zone",
    "ball_velocity_match",
    "ball_velocity_along_command",
    "face_ball",
    "drive_ball_along_command",
    "feet_too_close",
    "touch_cadence",
    "arm_posture",
  ):
    cfg.rewards.pop(name, None)

  cmd = {"command_name": COMMAND_NAME}
  cfg.rewards["ball_trapped"] = RewardTermCfg(
    func=mdp.ball_trapped, weight=2.0, params=dict(cmd)
  )
  cfg.rewards["settle_progress"] = RewardTermCfg(
    func=mdp.settle_progress, weight=2.0, params=dict(cmd)
  )
  cfg.rewards["inside_first_touch"] = RewardTermCfg(
    func=mdp.inside_first_touch, weight=6.0, params=dict(cmd)
  )
  cfg.rewards["touch_velocity_kill"] = RewardTermCfg(
    func=mdp.touch_velocity_kill, weight=1.5, params=dict(cmd)
  )
  cfg.rewards["approach_loose_ball"] = RewardTermCfg(
    func=mdp.approach_loose_ball, weight=1.0, params=dict(cmd)
  )
  cfg.rewards["stand_still"] = RewardTermCfg(
    func=mdp.stand_still_when_idle, weight=1.0, params=dict(cmd)
  )

  # The command is always zero, so the pose reward would use its tight
  # standing tolerance and fight every step towards the ball. Use the
  # walking tolerance throughout.
  pose = cfg.rewards["pose"]
  pose.weight = 2.0
  pose.params["std_standing"] = dict(pose.params["std_walking"])
  cfg.rewards["action_rate_l2"].weight = -0.3

  cfg.rewards["pelvis_height"] = RewardTermCfg(
    func=mdp.pelvis_height, weight=-20.0, params={"min_height": PELVIS_MIN_HEIGHT}
  )
  cfg.rewards["leg_ball_contact"] = RewardTermCfg(
    func=mdp.leg_ball_contact,
    weight=-5.0,
    # 1 N, not JOGA's 5 N: at 5 N the ball could rest against the shin for
    # the whole hold without registering, and half the contact was shin.
    params={"sensor_name": "leg_ball_contact", "force_threshold": 1.0},
  )
  cfg.rewards["foot_on_ball"] = RewardTermCfg(
    func=mdp.foot_on_ball, weight=-3.0, params=dict(cmd)
  )
  cfg.rewards["sole_contact"] = RewardTermCfg(
    func=mdp.sole_contact,
    weight=-1.0,
    params={
      **cmd,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*Ankle_Pitch.*",)),
    },
  )
  cfg.rewards["move_when_blind"] = RewardTermCfg(
    func=mdp.move_when_blind, weight=-1.0, params=dict(cmd)
  )
  arms = SceneEntityCfg("robot", joint_names=(r".*(Shoulder|Elbow).*",))
  cfg.rewards["arm_deviation"] = RewardTermCfg(
    func=mdp.joint_offset_l1, weight=-0.35, params={"asset_cfg": arms}
  )
  cfg.rewards["arm_speed"] = RewardTermCfg(
    func=mdp.joint_speed_excess,
    # Four times the kick's weight: at -0.1 the peak crept from 3.6 to 4.9
    # rad/s (6.4 at the 95th percentile) as the passes got harder.
    weight=-0.4,
    params={
      "max_speed": ARM_MAX_SPEED,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*(Shoulder|Elbow).*",)),
    },
  )
  cfg.rewards["neck_rate"] = RewardTermCfg(
    func=joint_vel_l2,
    weight=-0.005,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*[Hh]ead.*",))},
  )

  ##
  # Curriculum (JOGA Table VII, receiving).
  ##

  cfg.curriculum.pop("ball_command", None)
  if not play:
    cfg.curriculum["receive"] = CurriculumTermCfg(
      func=mdp.receive_stages,
      params={
        "command_name": COMMAND_NAME,
        "event_name": "launch_pass",
        "stages": RECEIVE_STAGES,
      },
    )
  return cfg


WALK_BANK_PATH = "policies/state_banks/k1_walk_bank.pt"


def booster_k1_receive_walk_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Receive on the move: the receive task started from mid-walk states.

  Skill chaining as for the kick (JOGA Sec. II-C), with the walking policy as
  the predecessor: most episodes start from a state recorded while a separate
  walking policy was walking, with the pass already on its way. Meant for
  fine-tuning a trained receive policy.
  """
  cfg = booster_k1_receive_env_cfg(play=play)
  # The pass is aimed from the robot's pose, so the walking state has to be
  # restored before the pass is launched.
  launch = cfg.events.pop("launch_pass")
  cfg.events["reset_from_walk_bank"] = EventTermCfg(
    func=mdp.reset_from_state_bank,
    mode="reset",
    params={"bank_path": WALK_BANK_PATH, "fraction": 0.75},
  )
  cfg.events["launch_pass"] = launch
  return cfg


FIRST_TOUCH_WINDOW_S = 0.4


def _first_touch_env_cfg(
  play: bool,
  speed_range: tuple[float, float],
  heading_deg: float,
  std: float,
  after: str,
  direction_weight: float = 8.0,
  direction_std: float = 0.2,
  from_passer: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Receive a pass and send it on with the first touch.

  Built on receive-on-the-move. The command is now the ball velocity wanted
  straight off the first touch, in the same convention as the dribble and the
  kick. The trap rewards (which want the ball stopped) are replaced by
  first-touch velocity and direction rewards, scored for ``0.4 s`` after the
  first foot touch, plus what to do afterwards.
  """
  cfg = booster_k1_receive_walk_env_cfg(play=play)
  command = cfg.commands[COMMAND_NAME]
  assert isinstance(command, ReceiveCommandCfg)
  command.speed_range = speed_range
  command.rel_standing_envs = 0.0
  command.initial_heading_range = (-heading_deg * _DEG, heading_deg * _DEG)
  command.redirect_window_s = FIRST_TOUCH_WINDOW_S
  command.redirect_from_passer = from_passer
  for name in ("ball_trapped", "settle_progress", "touch_velocity_kill"):
    cfg.rewards.pop(name, None)
  cfg.rewards["inside_first_touch"].weight = 2.0
  cmd = {"command_name": COMMAND_NAME}
  cfg.rewards["redirect_velocity"] = RewardTermCfg(
    func=mdp.redirect_velocity, weight=15.0, params={**cmd, "std": std}
  )
  cfg.rewards["redirect_direction"] = RewardTermCfg(
    func=mdp.redirect_direction,
    weight=direction_weight,
    params={**cmd, "std": direction_std},
  )
  if after == "follow":
    cfg.rewards["follow_ball"] = RewardTermCfg(
      func=mdp.follow_ball, weight=2.0, params=dict(cmd)
    )
  else:
    cfg.rewards["stay_still_after_touch"] = RewardTermCfg(
      func=mdp.stay_still_after_touch,
      weight=2.0,
      params={**cmd, "yaw_weight": 1.0},
    )
    cfg.rewards["spin_during_touch"] = RewardTermCfg(
      func=mdp.spin_during_touch, weight=-0.3, params=dict(cmd)
    )
    cfg.rewards["hold_heading_after_touch"] = RewardTermCfg(
      func=mdp.hold_heading_after_touch, weight=2.0, params=dict(cmd)
    )
  # The squeeze-into-the-ground check from the kick.
  ball_contact = ContactSensorCfg(
    name="ball_any_contact",
    primary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
    fields=("found", "dist"),
    reduce="mindist",
    num_slots=1,
    history_length=cfg.decimation,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (ball_contact,)
  cfg.rewards["ball_pinch"] = RewardTermCfg(
    func=mdp.receive_pinch,
    weight=-20.0,  # A guard only, since the foot contact fix.
    params={**cmd, "sensor_name": "ball_any_contact", "allowance": 0.006},
  )
  return cfg


# Directional first touch aim fix (2026-11-20), off unless MJLAB_K1_TOUCH_AIM=1.
# On the real gains v4 missed by a median 11.5 deg whatever the size of the turn,
# worst at slow commands (66% within 20 deg at 0.5-0.7 m/s, 78% at 0.9-1.2): the
# velocity reward's fixed 0.3 m/s tolerance is ~35 deg at 0.5 m/s, and direction
# was scored from the instant of the touch, while the ball is still turning.
TOUCH_AIM = os.environ.get("MJLAB_K1_TOUCH_AIM", "0") == "1"


def booster_k1_first_touch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Directional first touch: take the pass into space at dribbling pace, up
  to 90 deg either side of the direction it came from, and stay with it so
  the dribble can take over."""
  cfg = _booster_k1_first_touch_env_cfg(play)
  if TOUCH_AIM:
    cfg.rewards["redirect_velocity"].params["relative_std"] = 0.4
    cfg.rewards["redirect_direction_late"] = RewardTermCfg(
      func=mdp.redirect_direction,
      weight=12.0,
      params={"command_name": COMMAND_NAME, "std": 0.15, "start_s": 0.2},
    )
  return cfg


def _booster_k1_first_touch_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
  # v1 (velocity std 0.4, direction weight 8 / std 0.2 rad) took the ball the
  # right pace but a median 23 deg off line; tighter and heavier on direction.
  return _first_touch_env_cfg(
    play,
    (0.5, 1.2),
    90.0,
    std=0.3,
    after="follow",
    # Tried 15 / 0.12 rad on 2026-11-19 (k1_first_touch_v3): worse, median
    # 16.5 deg and 0.75x pace. 12 / 0.15 (v2) is the best so far.
    direction_weight=12.0,
    direction_std=0.15,
    # Within 90 deg of the direction the pass came from: sideways or back
    # towards the passer, never on past the robot.
    from_passer=True,
  )


def booster_k1_first_touch_pass_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """First-time pass: receive and pass on in one touch, 2-4 m/s, within
  90 deg either side of the direction the pass came from."""
  return _first_touch_env_cfg(
    play, (2.0, 4.0), 90.0, std=1.0, after="still", from_passer=True
  )
