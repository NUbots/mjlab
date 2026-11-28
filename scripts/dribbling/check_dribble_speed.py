"""Straight-line dribbling speed at fixed commands, for several checkpoints.

Each robot is given one constant command (no turns) for 12 s. Reports the
ball's speed along the command over the last 8 s, falls, and how often the
ball got more than 1 m away.

Run with: uv run python scripts/dribbling/check_dribble_speed.py <ckpt.pt>...
"""

import math
import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import BallVelocityCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Dribble-Flat-Booster-K1"
SPEEDS = (0.6, 1.0, 1.3, 1.5, 1.8)
N = 256


def main() -> None:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = N
  cfg.curriculum = {}
  cfg.episode_length_s = 60.0
  cfg.events.pop("push_robot", None)
  cfg.terminations.pop("ball_out_of_reach", None)
  cfg.commands["ball_velocity"].resampling_time_range = (1.0e6, 1.0e6)
  cfg.commands["ball_velocity"].rel_standing_envs = 0.0
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  term = base.command_manager.get_term("ball_velocity")
  assert isinstance(term, BallVelocityCommand)
  robot, ball = base.scene["robot"], base.scene["ball"]
  for ckpt in sys.argv[1:]:
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    print(f"RESULT {ckpt}")
    for speed in SPEEDS:
      obs, _ = env.reset()
      yaw = robot.data.heading_w + torch.empty(N, device="cuda:0").uniform_(
        -math.pi / 6, math.pi / 6
      )
      direction = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
      alive = torch.ones(N, dtype=torch.bool, device="cuda:0")
      lost = torch.zeros(N, dtype=torch.bool, device="cuda:0")
      along = torch.zeros(N, device="cuda:0")
      with torch.no_grad():
        for step in range(600):
          term.vel_command_w[:, :2] = speed * direction
          obs, _, dones, _ = env.step(policy(obs))
          alive &= ~dones.bool()
          rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
          lost |= alive & (rel.norm(dim=-1) > 1.0)
          if step >= 200:
            v = (ball.data.root_link_lin_vel_w[:, :2] * direction).sum(dim=-1)
            along += v / 400
      ok = alive & ~lost
      print(
        f"RESULT   command {speed:.1f} m/s: ball speed along it "
        f"{along[ok].mean():.2f} m/s; fell {(~alive).float().mean():.0%}; "
        f"ball got >1 m away {lost.float().mean():.0%}"
      )
  env.close()


if __name__ == "__main__":
  main()
