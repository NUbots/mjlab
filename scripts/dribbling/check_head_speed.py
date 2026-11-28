"""Peak head joint speed in kicks, against the head motor's 7.85 rad/s.

Run with: uv run python scripts/dribbling/check_head_speed.py <task> <ckpt.pt> lo hi
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def main() -> None:
  task, ckpt = sys.argv[1], sys.argv[2]
  lo, hi = float(sys.argv[3]), float(sys.argv[4])
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 512
  cfg.curriculum = {}
  cfg.commands["ball_velocity"].speed_range = (lo, hi)
  agent_cfg = load_rl_cfg(task)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  robot = base.scene["robot"]
  ids, _ = robot.find_joints((r".*[Hh]ead.*",))
  peak = torch.zeros(base.num_envs, device=base.device)
  obs, _ = env.reset()
  with torch.no_grad():
    for _ in range(int(base.max_episode_length) - 6):
      obs, _, _, _ = env.step(policy(obs))
      peak = torch.maximum(peak, robot.data.joint_vel[:, ids].abs().max(dim=-1).values)
  print(
    f"RESULT {ckpt} at {lo}-{hi} m/s: head peak speed mean {peak.mean():.1f}, p95 "
    f"{peak.quantile(0.95):.1f} rad/s; over the 7.85 rad/s motor limit in "
    f"{(peak > 7.85).float().mean():.0%} of kicks"
  )
  env.close()


if __name__ == "__main__":
  main()
