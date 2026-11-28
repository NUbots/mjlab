"""Where does a first-touch policy miss its direction?

Plays 2,048 passes and splits the ball's heading error 0.3 s after the first
touch by: how far the command turns the ball from straight back at the passer,
the commanded speed, the ball's speed arriving at the touch, the pass length,
and how many foot touches the robot made in that 0.3 s.

Run with:
  uv run python scripts/dribbling/diagnose_first_touch.py <task> <ckpt.pt>
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def _ang(v: torch.Tensor) -> torch.Tensor:
  return torch.atan2(v[:, 1], v[:, 0])


def _diff_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
  d = a - b
  return torch.rad2deg(torch.atan2(torch.sin(d), torch.cos(d))).abs()


def main() -> None:
  task, ckpt = sys.argv[1], sys.argv[2]
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 2048
  cfg.curriculum = {}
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
  n, dev = base.num_envs, base.device
  obs, _ = env.reset()
  cmd = rx.command[:, :2].clone()
  start_dist = (
    ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
  ).norm(dim=-1)
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  incoming = torch.full((n, 2), float("nan"), device=dev)
  after = torch.full((n, 2), float("nan"), device=dev)
  touches_at = torch.zeros(n, device=dev)
  prev = ball.data.root_link_lin_vel_w[:, :2].clone()
  settle = int(0.3 / base.step_dt)
  with torch.no_grad():
    for _ in range(int(base.max_episode_length) - 5):
      obs, _, dones, _ = env.step(policy(obs))
      alive &= ~dones.bool()
      first = alive & (rx.first_touch_steps == 0) & torch.isnan(incoming[:, 0])
      incoming = torch.where(first[:, None], prev, incoming)
      at = alive & (rx.first_touch_steps == settle)
      after = torch.where(at[:, None], ball.data.root_link_lin_vel_w[:, :2], after)
      touches_at = torch.where(at, rx.touch_count.float(), touches_at)
      prev = ball.data.root_link_lin_vel_w[:, :2].clone()
  ok = alive & ~torch.isnan(after[:, 0]) & ~torch.isnan(incoming[:, 0])
  err = _diff_deg(_ang(after), _ang(cmd))
  back = _ang(-incoming)
  turn = _diff_deg(_ang(cmd), back)
  cmd_speed = cmd.norm(dim=-1)
  arrive = incoming.norm(dim=-1)
  print(f"RESULT {task} {ckpt}: {int(ok.sum())} measured touches")
  print(
    f"RESULT all: median {err[ok].median():.1f} deg, within 20 deg "
    f"{(err[ok] < 20).float().mean():.0%}"
  )

  def split(name: str, x: torch.Tensor, edges: list[float]) -> None:
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
      b = ok & (x >= lo) & (x < hi)
      if b.sum() >= 20:
        print(
          f"RESULT   {name} {lo:g}-{hi:g}: n={int(b.sum())}, median "
          f"{err[b].median():.1f} deg, within 20 deg {(err[b] < 20).float().mean():.0%}"
        )

  split("turn from straight back at the passer (deg)", turn, [0, 30, 60, 90, 180])
  split("commanded speed (m/s)", cmd_speed, [0.5, 0.7, 0.9, 1.2])
  split("ball speed arriving (m/s)", arrive, [0, 1.5, 2.0, 2.5, 3.0, 5.0])
  split("pass length (m)", start_dist, [0, 3, 5, 8, 10])
  split("foot touches in the first 0.3 s", touches_at, [1, 2, 3, 10])
  env.close()


if __name__ == "__main__":
  main()
