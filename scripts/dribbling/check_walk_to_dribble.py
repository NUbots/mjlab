"""Hand-over: walk up to a still ball, then dribble it.

Each robot starts standing with the ball still on the ground 2-3 m away, up to
35 deg off its heading. The external walk policy walks it to the ball, steering
at the ball (forward 0.5 m/s, slowing to 0.2 m/s while the ball is more than
30 deg off; turn rate 1.5 x bearing, capped at 0.8 rad/s). When the ball is
within ``SWITCH_M`` (0.45-0.75 m, random per robot) control switches to the
dribble policy, commanded to take the ball at 0.8 m/s in a direction within
+-60 deg of the robot's heading. Reports falls during the walk and after the
switch, whether the ball stays within 1 m for 6 s, and the ball's speed along
the command.

Smoothness of the switch: the largest jump in any joint's position target at
the switch step, and the peak trunk angular speed and peak joint speed over the
first second after it (median and 95th percentile over robots).

Run with:
  uv run python scripts/dribbling/check_walk_to_dribble.py <dribble.pt> [walk.onnx]

The walk is the old (booster_mjlab) walk by default; an ONNX exported from
``Mjlab-Walk-Flat-Booster-K1`` (our own walk, head left alone) also works.

With ``RECORD=<out.pt>`` in the environment it also saves the robot and ball at
each switch, as a state bank the dribble can train from.
"""

import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

import onnx
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp.ball_command import BallVelocityCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, str(Path(__file__).parent))
from demo_walk_receive import WALK_ONNX  # noqa: E402
from own_walk import OwnWalkPolicy  # noqa: E402
from walk_onnx import WalkPolicy  # noqa: E402

TASK = "Mjlab-Dribble-Flat-Booster-K1"
NUM_ENVS = 1024
SWITCH_M = (0.45, 0.75)
DRIBBLE_S = 6.0
DRIBBLE_SPEED = 0.8
MAX_WALK_S = 12.0


def _yaw(q: torch.Tensor) -> torch.Tensor:
  return torch.atan2(
    2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
  )


def main() -> None:
  ckpt = sys.argv[1]
  walk_onnx = sys.argv[2] if len(sys.argv) > 2 else WALK_ONNX
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = NUM_ENVS
  cfg.curriculum = {}
  cfg.episode_length_s = 40.0
  cfg.events.pop("push_robot", None)
  reset = cfg.events["reset_robot_and_ball"].params
  reset["ball_distance_range"] = (2.0, 3.0)
  reset["ball_bearing_range"] = (-0.6, 0.6)
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  dribble = runner.get_inference_policy(device="cuda:0")
  meta = {p.key: p.value for p in onnx.load(walk_onnx).metadata_props}
  own = "action_joint_names" in meta and "twist_command" in meta["observation_names"]
  walk = OwnWalkPolicy(walk_onnx, base) if own else WalkPolicy(walk_onnx, base)
  cmd = base.command_manager.get_term("ball_velocity")
  assert isinstance(cmd, BallVelocityCommand)
  robot, ball = base.scene["robot"], base.scene["ball"]
  n, dev, dt = base.num_envs, base.device, base.step_dt

  switch_at = torch.empty(n, device=dev).uniform_(*SWITCH_M)
  offset = torch.empty(n, device=dev).uniform_(-math.pi / 3, math.pi / 3)
  direction = torch.zeros(n, 2, device=dev)
  dribbling = torch.zeros(n, dtype=torch.bool, device=dev)
  ended = torch.zeros(n, dtype=torch.bool, device=dev)
  fell_walk = torch.zeros(n, dtype=torch.bool, device=dev)
  fell_dribble = torch.zeros(n, dtype=torch.bool, device=dev)
  kept = torch.ones(n, dtype=torch.bool, device=dev)
  steps = torch.zeros(n, dtype=torch.long, device=dev)
  along = torch.zeros(n, device=dev)
  walk_time = torch.zeros(n, device=dev)
  jump = torch.zeros(n, device=dev)
  peak_ang = torch.zeros(n, device=dev)
  peak_joint = torch.zeros(n, device=dev)
  settle = int(1.0 / dt)
  limit = int(DRIBBLE_S / dt)
  record = os.environ.get("RECORD", "")
  bank: dict[str, list[torch.Tensor]] = {}
  origins = base.scene.env_origins
  obs, _ = env.reset()
  with torch.no_grad():
    for _ in range(int((MAX_WALK_S + DRIBBLE_S) / dt)):
      rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
      dist = rel.norm(dim=-1)
      yaw = _yaw(robot.data.root_link_quat_w)
      bearing = torch.atan2(rel[:, 1], rel[:, 0]) - yaw
      bearing = torch.atan2(torch.sin(bearing), torch.cos(bearing))
      switch = ~dribbling & ~ended & (dist < switch_at)
      if switch.any() and record:
        robot_pose = robot.data.root_link_pose_w.clone()
        ball_pose = ball.data.root_link_pose_w.clone()
        robot_pose[:, :3] -= origins
        ball_pose[:, :3] -= origins
        anchor = robot_pose[:, :2].clone()
        robot_pose[:, :2] -= anchor
        ball_pose[:, :2] -= anchor
        snapshot = {
          "robot_root_pose": robot_pose,
          "robot_root_vel": robot.data.root_link_vel_w.clone(),
          "joint_pos": robot.data.joint_pos.clone(),
          "joint_vel": robot.data.joint_vel.clone(),
          "ball_root_pose": ball_pose,
          "ball_root_vel": ball.data.root_link_vel_w.clone(),
        }
        for key, value in snapshot.items():
          bank.setdefault(key, []).append(value[switch].cpu())
      if switch.any():
        dribbling |= switch
        heading = yaw + offset
        new = torch.stack([torch.cos(heading), torch.sin(heading)], dim=-1)
        direction = torch.where(switch[:, None], new, direction)
      twist = torch.zeros(n, 3, device=dev)
      twist[:, 0] = torch.where(bearing.abs() > 0.5, 0.2, 0.5)
      twist[:, 2] = (1.5 * bearing).clamp(-0.8, 0.8)
      cmd.vel_command_w[:, :2] = torch.where(
        dribbling[:, None], DRIBBLE_SPEED * direction, cmd.vel_command_w[:, :2]
      )
      cmd.turn_rate[:] = 0.0
      action = torch.where(dribbling[:, None], dribble(obs), walk(twist))
      before = robot.data.joint_pos_target.clone()
      obs, _, dones, _ = env.step(action)
      if switch.any():
        step_jump = (robot.data.joint_pos_target - before).abs().max(dim=-1).values
        jump = torch.where(switch, step_jump, jump)
      early = dribbling & ~ended & (steps < settle)
      ang = robot.data.root_link_ang_vel_b.norm(dim=-1)
      peak_ang = torch.where(early, torch.maximum(peak_ang, ang), peak_ang)
      jv = robot.data.joint_vel.abs().max(dim=-1).values
      peak_joint = torch.where(early, torch.maximum(peak_joint, jv), peak_joint)
      done = dones.bool()
      down = robot.data.projected_gravity_b[:, 2] > -0.5
      live_walk = ~dribbling & ~ended
      live = dribbling & ~ended & (steps < limit)
      fell_walk |= live_walk & (done | down)
      fell_dribble |= live & (done | down)
      walk_time += live_walk.float() * dt
      steps += live.long()
      rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
      kept &= ~(live & (rel.norm(dim=-1) > 1.0))
      v = (ball.data.root_link_lin_vel_w[:, :2] * direction).sum(dim=-1)
      along += torch.where(live, v, torch.zeros_like(v))
      ended |= (done | down) & ~(dribbling & (steps >= limit))
      if ((dribbling & (steps >= limit)) | ended).all():
        break

  if record:
    stacked = {key: torch.cat(values) for key, values in bank.items()}
    torch.save({**stacked, "source": f"walk approach, {walk_onnx}"}, record)
    print(f"Saved {len(stacked['joint_pos'])} states to {record}")
  reached = dribbling
  done = reached & (steps >= limit) & ~fell_dribble
  r = reached.float().sum().clamp(min=1)
  print(f"RESULT walk -> dribble ({walk_onnx} -> {ckpt})")
  print(
    f"RESULT walk to the ball: fell {fell_walk.float().mean():.1%}; reached "
    f"{reached.float().mean():.0%} (median {walk_time[reached].median():.1f} s)"
  )
  print(
    f"RESULT after the switch: fell {(fell_dribble & reached).float().sum() / r:.1%}; "
    f"ball kept within 1 m for {DRIBBLE_S:.0f} s {(done & kept).float().sum() / r:.0%}; "
    f"ball speed along the command {(along[done & kept] / limit).mean():.2f} m/s "
    f"(commanded {DRIBBLE_SPEED})"
  )

  def q(x: torch.Tensor) -> str:
    x = x[reached]
    return f"{x.median():.2f} / {x.quantile(0.95):.2f}"

  print(
    f"RESULT smoothness (median / 95th pct): joint target jump at the switch "
    f"{q(jump)} rad; first 1 s peak trunk angular speed {q(peak_ang)} rad/s, "
    f"peak joint speed {q(peak_joint)} rad/s"
  )
  env.close()


if __name__ == "__main__":
  main()
