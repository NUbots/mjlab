"""Get-up-from-any-pose task configuration (robot-agnostic).

The robot starts lying on flat ground in a random orientation (face down, face
up, on a side, or anywhere between) and is rewarded for reaching and
holding its default standing pose. Robot-specific sensors and names are set per
robot (see ``config/k1/env_cfgs.py``).
"""

import math
from typing import Any

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.get_up_any import mdp as get_up_mdp
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

STEPS_PER_ITER = 24
"""Env steps per PPO iteration; must match ``num_steps_per_env`` in the RL config.
Curriculum stages are written in iterations and converted with this."""

DR_STAGE_ITERATIONS = (0, 1500, 3000)
"""PPO iterations at which each randomization stage begins."""

TRUNK_SPEED_RAMP_ITERATIONS = 1000
"""PPO iterations over which the trunk speed penalty ramps in, once the assist
force is gone."""

_DR_STAGES: tuple[dict[str, Any], ...] = (
  # Easy: no pushes, near-nominal robot and ground.
  {
    "push": {},
    "ground_friction": (0.8, 1.0),
    "foot_friction": (0.8, 1.2),
    "pd_gains": (0.9, 1.1),
    "motor_strength": (0.95, 1.05),
  },
  {
    "push": {
      "x": (-0.25, 0.25),
      "y": (-0.25, 0.25),
      "roll": (-0.15, 0.15),
      "pitch": (-0.15, 0.15),
      "yaw": (-0.15, 0.15),
    },
    "ground_friction": (0.5, 1.1),
    "foot_friction": (0.6, 1.3),
    "pd_gains": (0.8, 1.2),
    "motor_strength": (0.85, 1.05),
  },
  # Full: weaker motors (worn, hot or low battery) more than stronger ones.
  {
    "push": {
      "x": (-0.5, 0.5),
      "y": (-0.5, 0.5),
      "roll": (-0.3, 0.3),
      "pitch": (-0.3, 0.3),
      "yaw": (-0.3, 0.3),
    },
    "ground_friction": (0.3, 1.2),
    "foot_friction": (0.4, 1.5),
    "pd_gains": (0.75, 1.25),
    "motor_strength": (0.7, 1.05),
  },
)


def make_get_up_any_env_cfg(
  lying_height: float,
  standing_height: float,
  spawn_height_range: tuple[float, float],
  assist_force: float,
  lying_max_height: float,
) -> ManagerBasedRlEnvCfg:
  """Create the base get-up-from-any-pose configuration.

  Args:
      lying_height: Typical root height when the robot rests on the ground.
      standing_height: Root height in the default (standing) keyframe.
      spawn_height_range: Root height at the start of each simulated fall that
          builds the settled-state bank, clear of the ground.
      assist_force: Initial upward pull on the trunk, in newtons. It drops by a
          tenth each time 80% of a batch of ``num_envs`` episodes end standing.
      lying_max_height: Maximum root height of a settled fall for it to count
          as lying and enter the start-state bank.
  """

  ##
  # Observations
  ##

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      params={"biased": True},
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
    # Heading error from the fall heading (sin, cos), so the policy knows which
    # way to turn once up. On the robot: latch the IMU yaw's tilt-free heading
    # when a fall is detected and compare against it.
    "fall_heading_error": ObservationTermCfg(
      func=get_up_mdp.fall_heading_error,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
  }

  critic_terms = {
    **actor_terms,
    # Ground-truth joint state, without encoder bias or noise.
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "root_height": ObservationTermCfg(func=get_up_mdp.root_height),
    "fall_heading_error": ObservationTermCfg(func=get_up_mdp.fall_heading_error),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms, concatenate_terms=True, enable_corruption=True
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms, concatenate_terms=True, enable_corruption=False
    ),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.5,  # Set per robot.
      use_default_offset=True,
    )
  }

  ##
  # Events
  ##

  events = {
    # Start lying still on the ground in any orientation, from a bank of
    # simulated falls.
    "reset_settled": EventTermCfg(
      func=get_up_mdp.ResetFromSettledStates,
      mode="reset",
      params={
        "bank_size": 4096,
        # Longer than the front task: falls start higher, from any orientation.
        "settle_time_s": 3.0,
        "height_range": spawn_height_range,
        # Every orientation; narrow these to bias the start pose.
        "roll_range": (-math.pi, math.pi),
        "pitch_range": (-math.pi, math.pi),
        "joint_position_range": (-0.5, 0.5),
        "lying_max_height": lying_max_height,
        "standing_fraction": 0.2,
        "asset_cfg": SceneEntityCfg("robot"),
      },
    ),
    # Pull the trunk up to help the policy find its way to standing; faded out
    # by the curriculum as it succeeds.
    "assist_force": EventTermCfg(
      func=get_up_mdp.apply_assist_force,
      mode="step",
      params={
        "force": assist_force,
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per robot.
      },
    ),
    # Shove the robot now and then, while getting up and once standing.
    # Strength follows the curriculum (none at first).
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(2.0, 5.0),
      params={"velocity_range": _DR_STAGES[0]["push"]},
    ),
    ##
    # Domain randomization. Terms with mode="reset" are re-sampled every
    # episode and widen over training (see the curriculum below); the rest
    # are fixed per env for the run.
    ##
    # Contacts between the ground and non-foot geoms take the larger friction
    # of the two, so the ground's value sets body-ground friction.
    "ground_friction": EventTermCfg(
      mode="reset",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("terrain", geom_names=(".*",)),
        "operation": "abs",
        "ranges": _DR_STAGES[0]["ground_friction"],
      },
    ),
    # Feet have contact priority, so their own friction sets foot-ground
    # friction. Independent per foot.
    "foot_friction": EventTermCfg(
      mode="reset",
      func=mdp.dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per robot.
        "operation": "abs",
        "ranges": _DR_STAGES[0]["foot_friction"],
        "shared_random": False,
      },
    ),
    # Mass and inertia of every link, scaled together by exp(2 * alpha):
    # about +/-20%, with small COM shifts.
    "link_inertia": EventTermCfg(
      mode="startup",
      func=mdp.dr.pseudo_inertia,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
        "alpha_range": (-0.1, 0.1),
        "t_range": (-0.01, 0.01),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=mdp.dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per robot.
        "operation": "add",
        "ranges": {0: (-0.04, 0.04), 1: (-0.03, 0.03), 2: (-0.04, 0.04)},
      },
    ),
    "pd_gains": EventTermCfg(
      mode="reset",
      func=mdp.dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=".*"),
        "operation": "scale",
        "kp_range": _DR_STAGES[0]["pd_gains"],
        "kd_range": _DR_STAGES[0]["pd_gains"],
      },
    ),
    "motor_strength": EventTermCfg(
      mode="reset",
      func=mdp.dr.effort_limits,
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=".*"),
        "operation": "scale",
        "effort_limit_range": _DR_STAGES[0]["motor_strength"],
      },
    ),
    "joint_friction": EventTermCfg(
      mode="startup",
      func=mdp.dr.joint_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "abs",
        "ranges": (0.0, 0.3),
      },
    ),
    "joint_damping": EventTermCfg(
      mode="startup",
      func=mdp.dr.joint_damping,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "abs",
        "ranges": (0.0, 0.5),
      },
    ),
    "joint_armature": EventTermCfg(
      mode="startup",
      func=mdp.dr.joint_armature,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "operation": "scale",
        "ranges": (0.8, 1.2),
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=mdp.dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.03, 0.03),
      },
    ),
  }

  ##
  # Rewards
  ##

  # Standing gate: ramps from 0 at 80% to 1 at 95% of standing height.
  gate_height = (0.8 * standing_height, 0.95 * standing_height)

  rewards = {
    # Get up.
    # Squared, so most of it is paid near full height and a half-height pose
    # (kneeling, a foot still under the hips) is a poor place to stop.
    "height": RewardTermCfg(
      func=get_up_mdp.height_progress,
      weight=1.0,
      params={
        "lying_height": lying_height,
        "standing_height": standing_height,
        "exponent": 2.0,
      },
    ),
    "upright": RewardTermCfg(func=get_up_mdp.uprightness, weight=1.0),
    # Stand well once up.
    "standing_posture": RewardTermCfg(
      func=get_up_mdp.standing_posture,
      weight=1.0,
      params={"std": 0.3, "height_range": gate_height},
    ),
    # Face the way it fell once up, so localization survives the fall. Zero until
    # upright, so it may roll over to get up and then turn on the spot.
    "fall_heading": RewardTermCfg(
      func=get_up_mdp.fall_heading,
      weight=1.0,
      params={"std": 0.4, "height_range": gate_height},
    ),
    "standing_still": RewardTermCfg(
      func=get_up_mdp.standing_still,
      weight=-0.5,
      params={"height_range": gate_height},
    ),
    # Get up at a controlled pace. Standing pays about 2.5/s more than lying, so
    # rushing pays unless it costs more than the time it saves: at this weight
    # the best pace is about 50% over the limit (20% at -5, almost twice it at -1).
    # Ramped in by the curriculum once the assist force is gone.
    "trunk_speed": RewardTermCfg(
      func=get_up_mdp.trunk_speed_over_limit,
      weight=-2.0,
      params={"vertical_limit": 0.3, "angular_limit": 2.0},
    ),
    # Feet must not skate across the ground (see feet_slip).
    "feet_slip": RewardTermCfg(
      func=get_up_mdp.feet_slip,
      weight=-0.5,
      params={
        "sensor_name": "feet_ground_contact",
        "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per robot.
      },
    ),
    # Only feet, shins, knees and hands may touch the ground. Penalized per geom,
    # including while lying, so the policy leaves the ground quickly and does not
    # settle in poses propped on the body.
    "illegal_ground_contact": RewardTermCfg(
      func=get_up_mdp.illegal_ground_contact,
      weight=-0.1,
      params={"sensor_name": "illegal_ground_contact"},
    ),
    # Kneeling and all fours are stable places to stop short of standing; make
    # them cost. The grace time leaves room for a slow get-up off knees and hands.
    "resting_ground_contact": RewardTermCfg(
      func=get_up_mdp.ground_contact_after_grace,
      weight=-0.3,
      params={"sensor_name": "resting_ground_contact", "grace_s": (6.0, 8.0)},
    ),
    # Joint protection. Torque above a near-continuous rating costs, heaviest on
    # the knees, which take the load of pushing up off the ground. Thresholds and
    # joints are set per robot.
    "knee_torque": RewardTermCfg(
      func=get_up_mdp.torque_over_threshold,
      weight=-1.0,
      params={
        "threshold": 30.0,
        "asset_cfg": SceneEntityCfg("robot"),  # Set per robot.
      },
    ),
    "leg_torque": RewardTermCfg(
      func=get_up_mdp.torque_over_threshold,
      weight=-0.5,
      params={
        "threshold": 30.0,
        "asset_cfg": SceneEntityCfg("robot"),  # Set per robot.
      },
    ),
    # Joint speed above 80% of the rated limit. Limits are set per robot.
    "joint_vel_limits": RewardTermCfg(
      func=get_up_mdp.joint_vel_over_limit,
      weight=-1.0,
      params={"velocity_limits": {}, "soft_ratio": 0.8},  # Set per robot.
    ),
    # Hard hits: feet landing, knees and shins dropped onto the ground.
    "foot_impact": RewardTermCfg(
      func=get_up_mdp.contact_impact,
      weight=-1.0,
      params={"sensor_name": "feet_ground_contact", "threshold": 1.5},
    ),
    "knee_impact": RewardTermCfg(
      func=get_up_mdp.contact_impact,
      weight=-2.0,
      params={"sensor_name": "knee_ground_contact", "threshold": 0.75},
    ),
    "airborne": RewardTermCfg(
      func=get_up_mdp.airborne,
      weight=-2.0,
      params={"sensor_name": "ground_contact"},
    ),
    # Regularization.
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-0.5,
      params={"sensor_name": "self_collision"},
    ),
    "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "joint_vel_l2": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1.0e-3),
    "joint_torques_l2": RewardTermCfg(func=mdp.joint_torques_l2, weight=-1.0e-5),
  }

  ##
  # Curriculum
  ##

  # Learn to get up on an easy robot first, then widen the randomization.
  curriculum: dict[str, CurriculumTermCfg] = {
    f"dr_{event_name}": CurriculumTermCfg(
      func=envs_mdp.event_curriculum,
      params={
        "event_name": event_name,
        "stages": [
          {
            "step": iteration * STEPS_PER_ITER,
            "params": {
              param: _DR_STAGES[i][key] for param, key in params_to_keys.items()
            },
          }
          for i, iteration in enumerate(DR_STAGE_ITERATIONS)
        ],
      },
    )
    for event_name, params_to_keys in {
      "push_robot": {"velocity_range": "push"},
      "ground_friction": {"ranges": "ground_friction"},
      "foot_friction": {"ranges": "foot_friction"},
      "pd_gains": {"kp_range": "pd_gains", "kd_range": "pd_gains"},
      "motor_strength": {"effort_limit_range": "motor_strength"},
    }.items()
  }
  curriculum["assist_force"] = CurriculumTermCfg(
    func=get_up_mdp.assist_force_curriculum,
    params={
      "event_name": "assist_force",
      "success_height": 0.9 * standing_height,
      "success_rate": 0.8,
      "force_step": 0.1 * assist_force,
    },
  )

  curriculum["trunk_speed"] = CurriculumTermCfg(
    func=get_up_mdp.reward_ramp_after_assist,
    params={
      "reward_name": "trunk_speed",
      "event_name": "assist_force",
      "ramp_steps": TRUNK_SPEED_RAMP_ITERATIONS * STEPS_PER_ITER,
    },
  )

  ##
  # Metrics
  ##

  metrics = {
    "standing": MetricsTermCfg(
      func=get_up_mdp.get_up_quality,
      params={
        "standing_height": 0.9 * standing_height,
        "fallen_height": 0.6 * standing_height,
      },
    ),
  }

  ##
  # Terminations
  ##

  # No fall terminations: lying on the ground is the start state.
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="plane",
        terrain_generator=None,
      ),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands={},
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per robot.
      distance=2.5,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      # Lying on the ground makes many more contacts than walking.
      nconmax=100,
      njmax=1500,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=15.0,
  )
