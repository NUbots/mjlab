"""Booster K1 standing-start kick environment.

The pass / shoot skill from JOGA (Table V, passing / shooting column), built
on the K1 dribbling environment so both skills share one scene, one action
space and one actor observation layout. That shared layout is what lets a
kick later be finetuned from states sampled mid-dribble (JOGA Sec. II-C).

The robot starts standing with a resting ball a short way ahead and is given
one commanded ball exit velocity for the episode. Rewards are phased around
the strike: get to the ball and face it, hit it at the commanded velocity,
then stand still rather than chase it.

One policy covers what JOGA splits into passing and shooting; their only
difference there is whether lofting the ball is penalized, and here it is.
"""

import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import flat_orientation_l2
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.dribbling import mdp
from mjlab.tasks.dribbling.config.booster_k1.env_cfgs import (
  BALL_RADIUS,
  COMMAND_NAME,
  booster_k1_dribble_env_cfg,
)
from mjlab.tasks.dribbling.mdp import BallCommandStage, KickCommandCfg

_STEPS_PER_ITER = 24

# Speeds follow JOGA Table VII's passing stages (published for the G1), spread
# out to leave room for the kick direction to widen from a forward cone to
# +-135 degrees of the starting heading. JOGA does not vary the direction.
_DEG = math.pi / 180.0
KICK_STAGES: list[BallCommandStage] = [
  {
    "step": 0,
    "speed_range": (1.5, 2.5),
    "initial_heading_range": (-45 * _DEG, 45 * _DEG),
  },
  {
    "step": 1_500 * _STEPS_PER_ITER,
    "initial_heading_range": (-90 * _DEG, 90 * _DEG),
  },
  {
    "step": 3_000 * _STEPS_PER_ITER,
    "speed_range": (2.0, 3.0),
    "initial_heading_range": (-135 * _DEG, 135 * _DEG),
  },
  {"step": 5_000 * _STEPS_PER_ITER, "speed_range": (2.5, 4.0)},
  {"step": 7_000 * _STEPS_PER_ITER, "speed_range": (3.0, 5.0)},
]
KICK_PLAY_SPEED_RANGE = (2.0, 3.5)
KICK_PLAY_HEADING_RANGE = (-135 * _DEG, 135 * _DEG)

STRIKE_ZONE = (0.15, 0.0)
EPISODE_LENGTH_S = 6.0
# Arm joint speed (rad/s) above which the kick is penalised.
ARM_MAX_SPEED = 5.0
# Head joint speed (rad/s) above which the kick is penalised (motor: 7.85).
HEAD_MAX_SPEED = 6.5


def booster_k1_kick_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create the Booster K1 standing-start kick configuration."""
  cfg = booster_k1_dribble_env_cfg(play=play)

  # A kick is short: walk up, strike, settle. The ball is meant to leave.
  cfg.episode_length_s = EPISODE_LENGTH_S
  cfg.terminations.pop("ball_out_of_reach", None)

  cfg.commands = {
    COMMAND_NAME: KickCommandCfg(
      # One command per episode.
      resampling_time_range=(1.0e6, 1.0e6),
      speed_range=KICK_PLAY_SPEED_RANGE if play else (1.5, 2.5),
      initial_heading_range=(
        KICK_PLAY_HEADING_RANGE if play else (-math.pi / 4, math.pi / 4)
      ),
      rel_standing_envs=0.0,
      debug_vis=True,
      leg_contact_sensor="leg_ball_contact",
      foot_contact_sensors=("left_foot_ball_contact", "right_foot_ball_contact"),
    )
  }

  reset = cfg.events["reset_robot_and_ball"]
  reset.params["ball_distance_range"] = (0.3, 0.8)
  reset.params["ball_bearing_range"] = (-0.4, 0.4)
  reset.params["ball_radius"] = BALL_RADIUS

  # The leg-ball and foot-ball contact sensors come with the dribble config.

  ##
  # Rewards (JOGA Table V, passing / shooting column).
  ##

  for name in (
    "ball_in_zone",
    "ball_velocity_match",
    "ball_velocity_along_command",
    "face_ball",
    "drive_ball_along_command",
    "feet_too_close",
    "touch_cadence",
  ):
    cfg.rewards.pop(name, None)

  # Arms may be used for balance, but not whipped: left free, the kick swung
  # the shoulders about 1 rad from the default pose at speeds that would be
  # dangerous on the real robot. The posture term is the dribble's; the speed
  # term is free below ARM_MAX_SPEED and steep above it.
  cfg.rewards["arm_speed"] = RewardTermCfg(
    func=mdp.joint_speed_excess,
    weight=-0.1,
    params={
      "max_speed": ARM_MAX_SPEED,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*(Shoulder|Elbow).*",)),
    },
  )
  # The head motor is rated to 7.85 rad/s; kicks snapped it past that in 61%
  # of kicks (2026-11-18). Free below 6.5 rad/s, steep above.
  cfg.rewards["head_speed"] = RewardTermCfg(
    func=mdp.joint_speed_excess,
    # -0.3 cut kicks over the limit from 61% to about 20%; -1.0 (v8, 2026-11-
    # 19) did no better at shot speeds, so the rest is left to a rate limit
    # on the robot.
    weight=-0.3,
    params={
      "max_speed": HEAD_MAX_SPEED,
      "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*[Hh]ead.*",)),
    },
  )

  cmd = {"command_name": COMMAND_NAME}
  cfg.rewards["ball_exit_velocity"] = RewardTermCfg(
    func=mdp.ball_exit_velocity, weight=15.0, params={**cmd, "loft_penalty": 0.2}
  )
  cfg.rewards["ball_exit_direction"] = RewardTermCfg(
    # 0.1 rad: at 0.2 the policy settled at a 6 degree median with a long tail.
    func=mdp.ball_exit_direction,
    weight=8.0,
    params={**cmd, "std": 0.1},
  )
  cfg.rewards["ball_in_strike_zone"] = RewardTermCfg(
    func=mdp.ball_in_strike_zone, weight=1.5, params={**cmd, "zone": STRIKE_ZONE}
  )
  cfg.rewards["face_ball"] = RewardTermCfg(
    func=mdp.face_ball_before_kick, weight=1.0, params=dict(cmd)
  )
  cfg.rewards["stay_still_after_kick"] = RewardTermCfg(
    # Must stay above what the robot earns before the strike (strike zone
    # plus face ball, 1.5 once the zone weight has faded): at 1.0 it paid
    # better to stand by the ball and never kick.
    func=mdp.stay_still_after_kick,
    weight=2.0,
    params={**cmd, "yaw_weight": 1.0},
  )
  cfg.rewards["spin_during_strike"] = RewardTermCfg(
    func=mdp.spin_during_strike, weight=-0.3, params=dict(cmd)
  )
  cfg.rewards["time_to_kick"] = RewardTermCfg(
    func=mdp.time_to_kick, weight=-0.25, params=dict(cmd)
  )
  cfg.rewards["flat_orientation"] = RewardTermCfg(func=flat_orientation_l2, weight=-1.5)
  if os.environ.get("MJLAB_K1_PINCH_PENALTY", "1") == "1":
    # Every contact the ball makes (ground and feet), deepest per substep.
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
      func=mdp.ball_pinch,
      # At -20 with a 3 mm allowance the squeeze only fell from 23 to 20 mm
      # (deepest substep contact) over 3,000 iterations. Slow, clean kicks
      # press about 5 mm, so allow 6 mm and penalise beyond it three times
      # harder.
      weight=-20.0,  # A guard only, since the foot contact fix.
      params={
        **cmd,
        "ball_radius": BALL_RADIUS,
        "sensor_name": "ball_any_contact",
        "allowance": 0.006,
      },
    )
  cfg.rewards["leg_ball_contact"] = RewardTermCfg(
    func=mdp.leg_ball_contact,
    weight=-1.0,
    params={"sensor_name": "leg_ball_contact", "force_threshold": 5.0},
  )

  ##
  # Curriculum (JOGA Table VII): the approach reward fades so the policy
  # commits to the kick, and the commanded speed climbs.
  ##

  cfg.curriculum.pop("ball_command", None)
  if not play:
    cfg.curriculum["kick_speed"] = CurriculumTermCfg(
      func=mdp.ball_command_stages,
      params={"command_name": COMMAND_NAME, "stages": KICK_STAGES},
    )
    cfg.curriculum["strike_zone_weight"] = CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "ball_in_strike_zone",
        "stages": [
          {"step": 0, "weight": 1.5},
          {"step": 400 * _STEPS_PER_ITER, "weight": 1.0},
          {"step": 1_200 * _STEPS_PER_ITER, "weight": 0.5},
        ],
      },
    )

  return cfg


STATE_BANK_PATH = "policies/state_banks/k1_dribble_bank.pt"
# Training banks for the kicks: MJLAB_K1_KICK_BANK swaps in another one, such as
# dribble states merged with the receive's hand-over states.
KICK_TRAIN_BANK = os.environ.get("MJLAB_K1_KICK_BANK", STATE_BANK_PATH)
STRIDE_SPEED_RANGE = (2.0, 5.0)


def booster_k1_kick_stride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Kick out of a dribble: the kick task started from mid-dribble states.

  Meant for fine-tuning a trained standing kick, so there is no curriculum:
  the full speed and direction ranges apply from the first iteration.
  """
  cfg = booster_k1_kick_env_cfg(play=play)
  cfg.events["reset_from_state_bank"] = EventTermCfg(
    func=mdp.reset_from_state_bank,
    mode="reset",
    params={"bank_path": KICK_TRAIN_BANK, "fraction": 0.75},
  )
  command = cfg.commands[COMMAND_NAME]
  assert isinstance(command, KickCommandCfg)
  command.speed_range = STRIDE_SPEED_RANGE
  command.initial_heading_range = KICK_PLAY_HEADING_RANGE
  # The ball arrives rolling at dribbling speed; only a real kick is a strike.
  command.strike_speed_fraction = 0.7
  cfg.curriculum.pop("kick_speed", None)
  cfg.curriculum.pop("strike_zone_weight", None)
  cfg.rewards["ball_in_strike_zone"].weight = 0.5
  return cfg


def booster_k1_kick_power_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Kick out of a dribble, plus forward power shots, kept on the ground.

  Fine-tunes the stride kick. Half the kicks keep the stride task's range
  (2-5 m/s, +-135 deg, inside of the foot); the other half are shots within
  +-45 deg of the heading at 5-8 m/s, where the toe is allowed (the inside-
  foot requirement fades out above 4.5 m/s). Trained with the motor torque-
  speed curves on, so the power found is power the motors can produce.
  """
  cfg = booster_k1_kick_stride_env_cfg(play=play)
  command = cfg.commands[COMMAND_NAME]
  assert isinstance(command, KickCommandCfg)
  command.power_fraction = 0.5
  # MJLAB_K1_POWER_SPEED="lo,hi" raises the bar for a later fine-tune.
  power = os.environ.get("MJLAB_K1_POWER_SPEED", "5.0,8.0").split(",")
  command.power_speed_range = (float(power[0]), float(power[1]))
  command.power_heading_range = (-45 * _DEG, 45 * _DEG)
  # A universal kick that keeps the ball on the ground at every speed, passes
  # and shots alike (JOGA's passing loft penalty, 0.2). A lofted "air shot"
  # is to be a separate fine-tune on top of this, called tactically.
  cfg.rewards["ball_exit_velocity"].params["loft_penalty"] = 0.2
  return cfg


AIR_SHOT_LAUNCH_DEG = 30.0


def booster_k1_kick_air_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Air shot: the universal kick's speeds and directions, ball lifted.

  A separate policy, fine-tuned from the ground-keeping kick, for the
  controller to call when the ball should go over something. The commanded
  (vx, vy) is the ball's ground speed and direction as before; the ball should
  also rise at ``AIR_SHOT_LAUNCH_DEG`` (at 6 m/s: 3.5 m/s upwards, peaking
  about 0.6 m high).
  """
  cfg = booster_k1_kick_power_env_cfg(play=play)
  cfg.rewards["ball_exit_velocity"].params["launch_angle_deg"] = AIR_SHOT_LAUNCH_DEG
  return cfg
