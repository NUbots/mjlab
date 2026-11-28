"""Dribbling task events."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.entity import Entity
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _uniform(rng: tuple[float, float], n: int, device: str) -> torch.Tensor:
  return torch.empty(n, device=device).uniform_(*rng)


def reset_robot_and_ball(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  robot_xy_range: tuple[float, float] = (-0.5, 0.5),
  robot_z_range: tuple[float, float] = (0.01, 0.05),
  robot_yaw_range: tuple[float, float] = (-3.14159, 3.14159),
  ball_distance_range: tuple[float, float] = (0.4, 1.0),
  ball_bearing_range: tuple[float, float] = (-0.4, 0.4),
  ball_radius: float = 0.11,
) -> None:
  """Reset the robot's root pose and put a resting ball ahead of it.

  One event rather than two because the ball is placed relative to the pose
  the robot was just given, and kinematics are not forwarded between reset
  events, so the robot's world pose cannot be read back from the sim here.

  JOGA Table VI: robot xy in +/-0.5 m, yaw uniform, ball 0.4-1.0 m ahead.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)
  robot: Entity = env.scene["robot"]
  ball: Entity = env.scene["ball"]
  origins = env.scene.env_origins[env_ids]

  root = robot.data.default_root_state[env_ids].clone()
  x = _uniform(robot_xy_range, n, env.device)
  y = _uniform(robot_xy_range, n, env.device)
  z = _uniform(robot_z_range, n, env.device)
  yaw = _uniform(robot_yaw_range, n, env.device)
  pos = root[:, 0:3] + torch.stack([x, y, z], dim=-1) + origins
  zeros = torch.zeros_like(yaw)
  quat = quat_mul(root[:, 3:7], quat_from_euler_xyz(zeros, zeros, yaw))
  robot.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(root[:, 7:13], env_ids=env_ids)

  dist = _uniform(ball_distance_range, n, env.device)
  bearing = yaw + _uniform(ball_bearing_range, n, env.device)
  ball_pos = torch.stack(
    [
      pos[:, 0] + dist * torch.cos(bearing),
      pos[:, 1] + dist * torch.sin(bearing),
      origins[:, 2] + ball_radius,
    ],
    dim=-1,
  )
  ball_quat = torch.zeros(n, 4, device=env.device)
  ball_quat[:, 0] = 1.0
  ball.write_root_link_pose_to_sim(
    torch.cat([ball_pos, ball_quat], dim=-1), env_ids=env_ids
  )
  ball.write_root_link_velocity_to_sim(
    torch.zeros(n, 6, device=env.device), env_ids=env_ids
  )


STATE_BANK_KEYS = (
  "robot_root_pose",
  "robot_root_vel",
  "joint_pos",
  "joint_vel",
  "ball_root_pose",
  "ball_root_vel",
)


def reset_from_state_bank(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  bank_path: str,
  fraction: float = 0.75,
) -> None:
  """Start a share of the episodes from states recorded mid-dribble.

  JOGA's distributional skill chaining: the kick is fine-tuned from the states
  the frozen dribbling policy actually produces, so the hand-over from one
  policy to the other starts somewhere the kick has practised. The bank is
  written by ``scripts/dribbling/collect_state_bank.py``; positions in it are
  relative to the robot's xy at the recorded instant, and each state is
  restored at a random heading.

  Must come after the other reset events, which it overrides for the chosen
  environments. The rest keep their standing start.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  cache = f"_state_bank_{Path(bank_path).stem}"
  bank: dict[str, torch.Tensor] | None = getattr(env, cache, None)
  if bank is None:
    loaded = torch.load(Path(bank_path), map_location=env.device)
    bank = {key: loaded[key] for key in STATE_BANK_KEYS if key in loaded}
    setattr(env, cache, bank)
  chosen = env_ids[torch.rand(len(env_ids), device=env.device) < fraction]
  n = len(chosen)
  if n == 0:
    return
  rows = torch.randint(len(bank["joint_pos"]), (n,), device=env.device)
  robot: Entity = env.scene["robot"]
  ball: Entity = env.scene["ball"]
  origins = env.scene.env_origins[chosen]

  # Re-place each state at a fresh heading (JOGA Eq. 8): rotate everything
  # about the vertical through the robot, which sits at the bank's origin.
  yaw = _uniform((-math.pi, math.pi), n, env.device)
  zeros = torch.zeros_like(yaw)
  turn = quat_from_euler_xyz(zeros, zeros, yaw)

  def placed(pose: torch.Tensor) -> torch.Tensor:
    pos = quat_apply(turn, pose[:, :3]) + origins
    return torch.cat([pos, quat_mul(turn, pose[:, 3:7])], dim=-1)

  def turned(vel: torch.Tensor) -> torch.Tensor:
    return torch.cat([quat_apply(turn, vel[:, :3]), quat_apply(turn, vel[:, 3:])], -1)

  robot.write_root_link_pose_to_sim(
    placed(bank["robot_root_pose"][rows]), env_ids=chosen
  )
  robot.write_root_link_velocity_to_sim(
    turned(bank["robot_root_vel"][rows]), env_ids=chosen
  )
  robot.write_joint_state_to_sim(
    bank["joint_pos"][rows], bank["joint_vel"][rows], env_ids=chosen
  )
  # A bank recorded without a ball (walking states) leaves the ball alone.
  if "ball_root_pose" in bank:
    ball.write_root_link_pose_to_sim(
      placed(bank["ball_root_pose"][rows]), env_ids=chosen
    )
    ball.write_root_link_velocity_to_sim(
      turned(bank["ball_root_vel"][rows]), env_ids=chosen
    )


def launch_pass(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  distance_range: tuple[float, float] = (1.5, 2.5),
  bearing_range: tuple[float, float] = (-0.35, 0.35),
  offset_range: tuple[float, float] = (-0.1, 0.1),
  arrival_speed_range: tuple[float, float] = (1.0, 2.0),
  ball_radius: float = 0.0785,
  rolling_decel: float = 0.6,
  offset_angle: float = 0.0,
) -> None:
  """Roll a ground pass at the robot (JOGA Table VII, receiving).

  The ball starts ``distance`` away at ``bearing`` from the robot's heading
  and is aimed at a point ``offset`` to the side of the robot. Its launch
  speed is set so that it arrives at ``arrival_speed`` given the nominal
  rolling deceleration; JOGA specifies the pass speed without saying where it
  is measured, and on this ball a slow pass launched from range would stop
  short.

  ``offset_angle`` (rad) widens the offset with distance: the half-width is
  the larger of ``offset_range``'s and ``distance * tan(offset_angle)``, so a
  long pass misses the robot by the same angle as a short one and lands
  further to the side.

  Must come after the event that resets the robot's root pose, which it reads
  back from qpos (kinematics are not forwarded between reset events).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = len(env_ids)
  robot: Entity = env.scene["robot"]
  ball: Entity = env.scene["ball"]
  data = robot.data
  qpos = data.data.qpos[:, data.indexing.free_joint_q_adr][env_ids]
  pos, quat = qpos[:, :3], qpos[:, 3:7]
  yaw = torch.atan2(
    2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
    1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
  )
  dist = _uniform(distance_range, n, env.device)
  bearing = yaw + _uniform(bearing_range, n, env.device)
  offset = _uniform(offset_range, n, env.device)
  if offset_angle > 0.0:
    width = torch.clamp(dist * math.tan(offset_angle), min=offset_range[1])
    offset = (2.0 * torch.rand(n, device=env.device) - 1.0) * width
  arrival = _uniform(arrival_speed_range, n, env.device)

  start = pos[:, :2] + dist.unsqueeze(-1) * torch.stack(
    [torch.cos(bearing), torch.sin(bearing)], dim=-1
  )
  lateral = torch.stack([-torch.sin(yaw), torch.cos(yaw)], dim=-1)
  target = pos[:, :2] + offset.unsqueeze(-1) * lateral
  path = target - start
  length = torch.norm(path, dim=-1)
  direction = path / length.clamp(min=1e-6).unsqueeze(-1)
  speed = torch.sqrt(torch.square(arrival) + 2.0 * rolling_decel * length)
  vel = speed.unsqueeze(-1) * direction

  ball_pose = torch.zeros(n, 7, device=env.device)
  ball_pose[:, :2] = start
  ball_pose[:, 2] = env.scene.env_origins[env_ids, 2] + ball_radius
  ball_pose[:, 3] = 1.0
  ball_vel = torch.zeros(n, 6, device=env.device)
  ball_vel[:, :2] = vel
  # Rolling without slipping: omega = z x v / r.
  ball_vel[:, 3] = -vel[:, 1] / ball_radius
  ball_vel[:, 4] = vel[:, 0] / ball_radius
  ball.write_root_link_pose_to_sim(ball_pose, env_ids=env_ids)
  ball.write_root_link_velocity_to_sim(ball_vel, env_ids=env_ids)


@requires_model_fields("pair_friction", "pair_solref", "geom_solref")
def randomize_ball_contacts(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  foot_pairs: tuple[str, ...] = ("left_foot_ball", "right_foot_ball"),
  ball_geom: str = "ball/ball_geom",
  foot_friction_range: tuple[float, float] = (0.3, 0.8),
  foot_timeconst_range: tuple[float, float] = (0.01, 0.03),
  foot_damping_range: tuple[float, float] = (0.2, 1.0),
  ball_timeconst_range: tuple[float, float] = (0.04, 0.07),
  ball_damping_range: tuple[float, float] = (0.12, 0.3),
) -> None:
  """Randomize how the ball meets the feet and the floor, per environment.

  The foot-ball contacts are explicit pairs (sliding friction and solref); the
  ball-floor contact uses the ball geom's solref. The ranges take in mjlab's
  own values and NUSim's foot-ball contact (friction 0.5, solref (0.001, 1),
  here as stiff as a 5 ms step allows), as the real ball and carpet are not
  measured yet. NUSim's ball-floor solref (0.02, 0.11) is left out: at a 5 ms
  step a ball resting on the floor launches itself with a time constant under
  0.035 s and damping under 0.2 (NUSim steps at 1 ms).
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n = env_ids.shape[0]
  model = env.sim.model
  mj = env.sim.mj_model

  def sample(lo_hi: tuple[float, float]) -> torch.Tensor:
    lo, hi = lo_hi
    return lo + (hi - lo) * torch.rand(n, device=env.device)

  friction = sample(foot_friction_range)
  timeconst = sample(foot_timeconst_range)
  damping = sample(foot_damping_range)
  for name in foot_pairs:
    pid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_PAIR, name)
    if pid < 0:
      continue
    model.pair_friction[env_ids, pid, 0] = friction
    model.pair_friction[env_ids, pid, 1] = friction
    model.pair_solref[env_ids, pid, 0] = timeconst
    model.pair_solref[env_ids, pid, 1] = damping
  gid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_GEOM, ball_geom)
  if gid >= 0:
    model.geom_solref[env_ids, gid, 0] = sample(ball_timeconst_range)
    model.geom_solref[env_ids, gid, 1] = sample(ball_damping_range)
