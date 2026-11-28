"""Record mid-dribble states from a dribbling policy, for skill chaining.

The kick-in-stride task (``Mjlab-KickStride-Flat-Booster-K1``) starts most of
its episodes from these states. Positions are stored relative to the robot's
xy at the recorded instant.

Run with:
  uv run python scripts/dribbling/collect_state_bank.py <dribble_checkpoint.pt>
"""

import sys
from dataclasses import asdict
from pathlib import Path

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.config.booster_k1.kick_env_cfgs import STATE_BANK_PATH
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Dribble-Flat-Booster-K1"
NUM_ENVS = 1024
WARMUP_STEPS = 100  # 2 s: let the dribble get going after a reset.
SNAPSHOT_EVERY = 23  # Not a divisor of the gait period.
SNAPSHOTS = 40
BALL_REACH = 0.6  # m; only states with the ball at the robot's feet.


def main() -> None:
  ckpt = Path(sys.argv[1])
  out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(STATE_BANK_PATH)
  device = "cuda:0"
  # The training config: pushes, friction and command resampling included,
  # so the bank covers turns and recoveries, not only steady straight lines.
  env_cfg = load_env_cfg(TASK, play=False)
  env_cfg.scene.num_envs = NUM_ENVS
  env_cfg.curriculum = {}
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  robot, ball = base.scene["robot"], base.scene["ball"]
  origins = base.scene.env_origins
  bank: dict[str, list[torch.Tensor]] = {}
  obs, _ = env.reset()
  with torch.no_grad():
    for step in range(WARMUP_STEPS + SNAPSHOT_EVERY * SNAPSHOTS):
      obs, _, _, _ = env.step(policy(obs))
      if step < WARMUP_STEPS or (step - WARMUP_STEPS) % SNAPSHOT_EVERY:
        continue
      robot_pose = robot.data.root_link_pose_w.clone()
      ball_pose = ball.data.root_link_pose_w.clone()
      robot_pose[:, :3] -= origins
      ball_pose[:, :3] -= origins
      anchor = robot_pose[:, :2].clone()
      robot_pose[:, :2] -= anchor
      ball_pose[:, :2] -= anchor
      dist = ball_pose[:, :2].norm(dim=-1)
      upright = robot.data.projected_gravity_b[:, 2] < -0.9
      settled = base.episode_length_buf > WARMUP_STEPS
      keep = (dist < BALL_REACH) & upright & settled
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
  torch.save({**stacked, "source_checkpoint": str(ckpt)}, out)
  n = len(stacked["joint_pos"])
  ball_speed = stacked["ball_root_vel"][:, :2].norm(dim=-1)
  robot_speed = stacked["robot_root_vel"][:, :2].norm(dim=-1)
  dist = stacked["ball_root_pose"][:, :2].norm(dim=-1)
  print(f"Saved {n} states to {out}")
  print(
    f"robot speed mean {robot_speed.mean():.2f} max {robot_speed.max():.2f} m/s; "
    f"ball speed mean {ball_speed.mean():.2f}, p95 {ball_speed.quantile(0.95):.2f}, "
    f"above 1.2 m/s {(ball_speed > 1.2).float().mean():.0%}; "
    f"ball distance mean {dist.mean():.2f} m"
  )
  env.close()


if __name__ == "__main__":
  main()
