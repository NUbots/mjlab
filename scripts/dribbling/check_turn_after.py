"""How much the robot turns its body after a kick or first-time pass.

Run with: uv run python scripts/dribbling/check_turn_after.py <task> <ckpt.pt>
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import KickCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def _wrap(x: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(x), torch.cos(x))


def main() -> None:
  task, ckpt = sys.argv[1], sys.argv[2]
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1024
  cfg.curriculum = {}
  agent_cfg = load_rl_cfg(task)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(task)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
  runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
  policy = runner.get_inference_policy(device="cuda:0")
  term = base.command_manager.get_term("ball_velocity")
  robot = base.scene["robot"]
  n, dev = base.num_envs, base.device
  obs, _ = env.reset()
  cmd_ang = torch.atan2(term.command[:, 1], term.command[:, 0])
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  h_strike = torch.full((n,), float("nan"), device=dev)
  h_end = robot.data.heading_w.clone()
  turn_after = torch.zeros(n, device=dev)
  prev = robot.data.heading_w.clone()
  is_kick = isinstance(term, KickCommand)
  window = int(round(0.4 / base.step_dt))
  with torch.no_grad():
    for _ in range(int(base.max_episode_length) - 6):
      obs, _, dones, _ = env.step(policy(obs))
      alive &= ~dones.bool()
      h = robot.data.heading_w
      if is_kick:
        start = alive & term.struck & (term.steps_since_strike == 0)
        after = alive & term.struck & (term.steps_since_strike >= window)
      else:
        start = alive & (term.first_touch_steps == 0)
        after = alive & term.after_redirect
      h_strike = torch.where(start, h, h_strike)
      turn_after += torch.where(after, _wrap(h - prev).abs(), torch.zeros_like(h))
      prev = h.clone()
      h_end = torch.where(alive, h, h_end)
  ok = alive & ~torch.isnan(h_strike)
  net = torch.rad2deg(_wrap(h_end - h_strike)).abs()
  facing = torch.rad2deg(_wrap(cmd_ang - h_end)).abs()
  print(
    f"RESULT {ckpt}: body heading change from strike to end, median "
    f"{net[ok].median():.0f} deg; turning after the 0.4 s window, median "
    f"{torch.rad2deg(turn_after[ok]).median():.0f} deg; ends facing "
    f"{facing[ok].median():.0f} deg from where the ball was sent (median)"
  )
  env.close()


if __name__ == "__main__":
  main()
