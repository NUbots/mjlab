"""Get-up-from-front task configuration (robot-agnostic).

The robot starts lying face down on flat ground and is rewarded for reaching and
holding its default standing pose. Robot-specific sensors and names are set per
robot (see ``config/k1/env_cfgs.py``).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.get_up_front import mdp as get_up_mdp
from mjlab.tasks.velocity import mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig


def make_get_up_front_env_cfg(
  lying_height: float,
  standing_height: float,
  spawn_height_range: tuple[float, float],
) -> ManagerBasedRlEnvCfg:
  """Create the base get-up-from-front configuration.

  Args:
      lying_height: Root height when the robot rests face down.
      standing_height: Root height in the default (standing) keyframe.
      spawn_height_range: Root height at reset, clear of the ground.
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
    "reset_base": EventTermCfg(
      func=get_up_mdp.reset_root_face_down,
      mode="reset",
      params={"height_range": spawn_height_range},
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.3, 0.3),
        "velocity_range": (-0.1, 0.1),
        "asset_cfg": SceneEntityCfg("robot"),
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=mdp.dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "pd_gains": EventTermCfg(
      mode="startup",
      func=mdp.dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=".*"),
        "operation": "scale",
        "kp_range": (0.8, 1.2),
        "kd_range": (0.8, 1.2),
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
    "height": RewardTermCfg(
      func=get_up_mdp.height_progress,
      weight=1.0,
      params={"lying_height": lying_height, "standing_height": standing_height},
    ),
    "upright": RewardTermCfg(func=get_up_mdp.uprightness, weight=1.0),
    # Stand well once up.
    "standing_posture": RewardTermCfg(
      func=get_up_mdp.standing_posture,
      weight=1.0,
      params={"std": 0.3, "height_range": gate_height},
    ),
    "standing_still": RewardTermCfg(
      func=get_up_mdp.standing_still,
      weight=-0.1,
      params={"height_range": gate_height},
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
    curriculum={},
    metrics={},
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
    episode_length_s=10.0,
  )
