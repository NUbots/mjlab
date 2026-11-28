"""How far the arms come up while dribbling, by commanded ball speed.

Each robot gets one constant command for 12 s (straight, or straight while
turning at 0.8 rad/s for the "turning" rows). Over the last 8 s reports each
arm joint's mean and 95th-percentile distance from its default (rad), the
share of time either shoulder is more than 0.3 rad from its default, and falls.

Run with: uv run python scripts/dribbling/check_dribble_arms.py <ckpt.pt>...
"""

import math
import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import BallVelocityCommand, BallVelocityCommandCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Dribble-Flat-Booster-K1"
CASES = (
  (0.3, 0.0),
  (0.5, 0.0),
  (0.7, 0.0),
  (1.0, 0.0),
  (1.3, 0.0),
  (0.4, 0.8),
  (0.6, 0.8),
)
N = 256
GROUPS = {
  "shoulder pitch": "Shoulder_Pitch",
  "shoulder roll": "Shoulder_Roll",
  "elbow pitch": "Elbow_Pitch",
  "elbow yaw": "Elbow_Yaw",
}


def main() -> None:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = N
  cfg.curriculum = {}
  cfg.episode_length_s = 60.0
  cfg.events.pop("push_robot", None)
  cfg.terminations.pop("ball_out_of_reach", None)
  command_cfg = cfg.commands["ball_velocity"]
  assert isinstance(command_cfg, BallVelocityCommandCfg)
  command_cfg.resampling_time_range = (1.0e6, 1.0e6)
  command_cfg.rel_standing_envs = 0.0
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  term = base.command_manager.get_term("ball_velocity")
  assert isinstance(term, BallVelocityCommand)
  robot = base.scene["robot"]
  names = robot.joint_names
  ids = {g: [i for i, n in enumerate(names) if k in n] for g, k in GROUPS.items()}
  shoulders = ids["shoulder pitch"] + ids["shoulder roll"]
  for ckpt in sys.argv[1:]:
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    print(f"RESULT {ckpt}")
    for speed, rate in CASES:
      obs, _ = env.reset()
      yaw = robot.data.heading_w + torch.empty(N, device="cuda:0").uniform_(
        -math.pi / 6, math.pi / 6
      )
      side = torch.where(torch.rand(N, device="cuda:0") < 0.5, -1.0, 1.0)
      alive = torch.ones(N, dtype=torch.bool, device="cuda:0")
      offs = []
      with torch.no_grad():
        for step in range(600):
          if step == 0:
            term.vel_command_w[:, :2] = speed * torch.stack(
              [torch.cos(yaw), torch.sin(yaw)], dim=-1
            )
            term.turn_rate[:] = side * rate
          obs, _, dones, _ = env.step(policy(obs))
          alive &= ~dones.bool()
          if step >= 200:
            offs.append((robot.data.joint_pos - robot.data.default_joint_pos).abs())
      off = torch.stack(offs)[:, alive]  # [T, alive, J]
      parts = []
      for g, i in ids.items():
        x = off[..., i].flatten()
        parts.append(f"{g} {x.mean():.2f}/{x.quantile(0.95):.2f}")
      up = (off[..., shoulders] > 0.3).any(dim=-1).float().mean()
      label = f"{speed:.1f} m/s" + (f" turning {rate} rad/s" if rate else "")
      print(
        f"RESULT   {label:24s}: {'; '.join(parts)}; shoulder >0.3 rad {up:.0%}; "
        f"fell {(~alive).float().mean():.0%}"
      )
  env.close()


if __name__ == "__main__":
  main()
