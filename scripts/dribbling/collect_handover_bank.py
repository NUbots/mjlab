"""Record hand-over states from a receiving skill, for the next skill to start from.

Runs a receive-type policy (receive, directional first touch) on passes of
1.8-8 m and records the robot and ball at the moments control would pass to
the dribble or the kick: when the receive has settled the ball, or when the
first touch has redirected it, plus a few control steps later. Only states with
the robot upright and the ball within 1 m are kept. The format matches
``collect_state_bank.py``, so ``reset_from_state_bank`` can load it, or the
file can be merged with another bank by ``merge_state_banks.py``.

Run with:
  uv run python scripts/dribbling/collect_handover_bank.py <task> <ckpt.pt> <out.pt>
"""

import math
import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

NUM_ENVS = 1024
STEPS = 3000  # 60 s: several passes per robot.
SNAPSHOT_DELAYS = (0, 8, 16, 24)  # Control steps after the hand-over moment.
BALL_REACH = 1.0


def main() -> None:
  task, ckpt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = NUM_ENVS
  cfg.curriculum = {}
  params = cfg.events["launch_pass"].params
  params["distance_range"] = (1.8, 8.0)
  params["offset_angle"] = math.atan(0.45 / 4.0)
  agent_cfg = load_rl_cfg(task)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  rx = base.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  robot, ball = base.scene["robot"], base.scene["ball"]
  origins = base.scene.env_origins
  receive = "Receive" in task

  since = torch.full((NUM_ENVS,), -1, dtype=torch.long, device="cuda:0")
  bank: dict[str, list[torch.Tensor]] = {}
  obs, _ = env.reset()
  with torch.no_grad():
    for _ in range(STEPS):
      obs, _, dones, _ = env.step(policy(obs))
      done = dones.bool()
      flag = rx.settled if receive else rx.after_redirect
      since = torch.where(done, torch.full_like(since, -1), since)
      since = torch.where((since < 0) & flag & ~done, torch.zeros_like(since), since)
      take = torch.zeros_like(done)
      for delay in SNAPSHOT_DELAYS:
        take |= since == delay
      since = torch.where(since >= 0, since + 1, since)
      robot_pose = robot.data.root_link_pose_w.clone()
      ball_pose = ball.data.root_link_pose_w.clone()
      robot_pose[:, :3] -= origins
      ball_pose[:, :3] -= origins
      anchor = robot_pose[:, :2].clone()
      robot_pose[:, :2] -= anchor
      ball_pose[:, :2] -= anchor
      upright = robot.data.projected_gravity_b[:, 2] < -0.9
      keep = take & ~done & upright & (ball_pose[:, :2].norm(dim=-1) < BALL_REACH)
      snapshot = {
        "robot_root_pose": robot_pose,
        "robot_root_vel": robot.data.root_link_vel_w.clone(),
        "joint_pos": robot.data.joint_pos.clone(),
        "joint_vel": robot.data.joint_vel.clone(),
        "ball_root_pose": ball_pose,
        "ball_root_vel": ball.data.root_link_vel_w.clone(),
      }
      for key, value in snapshot.items():
        bank.setdefault(key, []).append(value[keep].cpu())

  stacked = {key: torch.cat(values) for key, values in bank.items()}
  out.parent.mkdir(parents=True, exist_ok=True)
  torch.save({**stacked, "source_checkpoint": ckpt, "task": task}, out)
  n = len(stacked["joint_pos"])
  dist = stacked["ball_root_pose"][:, :2].norm(dim=-1).mean()
  speed = stacked["ball_root_vel"][:, :2].norm(dim=-1).mean()
  print(f"Saved {n} states to {out} (ball {dist:.2f} m away, {speed:.2f} m/s)")
  env.close()


if __name__ == "__main__":
  main()
