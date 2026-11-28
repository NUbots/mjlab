"""Measure a first-touch policy (directional touch or first-time pass).

Over 1,024 passes: how often the first touch is made with a foot, the ball's
speed and heading straight off the touch against the command, falls, and
where the ball is 1.5 s after the touch.

Run with: uv run python scripts/dribbling/check_first_touch.py <task> <ckpt.pt>
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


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
  rx = base.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  ball = base.scene["ball"]
  n = base.num_envs
  dev = base.device
  obs, _ = env.reset()
  cmd = rx.command[:, :2].clone()
  heading0 = base.scene["robot"].data.heading_w.clone()
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  leg = torch.zeros(n, dtype=torch.bool, device=dev)
  peak = torch.zeros(n, device=dev)
  peak_vel = torch.zeros(n, 2, device=dev)
  later_dist = torch.full((n,), float("nan"), device=dev)
  later_steps = int(1.5 / base.step_dt)
  settle_steps = int(0.3 / base.step_dt)
  after_vel = torch.full((n, 2), float("nan"), device=dev)
  with torch.no_grad():
    for _ in range(int(base.max_episode_length) - 5):
      obs, _, dones, _ = env.step(policy(obs))
      alive &= ~dones.bool()
      leg |= alive & rx.leg_touch & rx.in_redirect_window
      vel = ball.data.root_link_lin_vel_w[:, :2]
      speed = vel.norm(dim=-1)
      better = alive & rx.in_redirect_window & (speed > peak)
      peak = torch.where(better, speed, peak)
      peak_vel = torch.where(better[:, None], vel, peak_vel)
      # The ball's velocity 0.3 s after the touch: the peak inside the
      # window can still be the incoming pass, before it has been turned.
      settled = alive & (rx.first_touch_steps == settle_steps)
      after_vel = torch.where(settled[:, None], vel, after_vel)
      at = alive & (rx.first_touch_steps == later_steps)
      later_dist = torch.where(at, rx.ball_pos_b[:, :2].norm(dim=-1), later_dist)
  touched = alive & (rx.touch_count > 0)
  cmd_speed = cmd.norm(dim=-1)
  ratio = peak / cmd_speed
  ang = torch.atan2(peak_vel[:, 1], peak_vel[:, 0]) - torch.atan2(cmd[:, 1], cmd[:, 0])
  err = torch.rad2deg(torch.atan2(torch.sin(ang), torch.cos(ang))).abs()
  m = touched & (peak > 0.3)
  print(f"RESULT {task} {ckpt}")
  print(
    f"RESULT stayed up {alive.float().mean():.0%}; foot touched "
    f"{touched.float().sum() / alive.float().sum():.0%}; shin/knee in the "
    f"touch {leg[touched].float().mean():.0%}; inside-of-foot first touch "
    f"{(rx.first_medial[touched] > 0.7).float().mean():.0%}"
  )
  print(
    f"RESULT ball off the touch: speed {ratio[m].mean():.2f}x commanded; "
    f"heading error mean {err[m].mean():.1f}, median {err[m].median():.1f} deg; "
    f"within 10 deg {(err[m] < 10).float().mean():.0%}"
  )
  ok = touched & ~torch.isnan(after_vel[:, 0])
  s2 = after_vel.norm(dim=-1)
  ang2 = torch.atan2(after_vel[:, 1], after_vel[:, 0]) - torch.atan2(
    cmd[:, 1], cmd[:, 0]
  )
  err2 = torch.rad2deg(torch.atan2(torch.sin(ang2), torch.cos(ang2))).abs()
  print(
    f"RESULT ball 0.3 s after the touch: speed {(s2[ok] / cmd_speed[ok]).mean():.2f}x "
    f"commanded (median {(s2[ok] / cmd_speed[ok]).median():.2f}); heading error "
    f"mean {err2[ok].mean():.1f}, median {err2[ok].median():.1f} deg; within 10 deg "
    f"{(err2[ok] < 10).float().mean():.0%}, within 20 deg {(err2[ok] < 20).float().mean():.0%}"
  )
  rel = torch.atan2(cmd[:, 1], cmd[:, 0]) - heading0
  rel = torch.rad2deg(torch.atan2(torch.sin(rel), torch.cos(rel))).abs()
  for lo, hi in ((0, 30), (30, 60), (60, 90)):
    b = ok & (rel >= lo) & (rel < hi)
    if b.sum() > 10:
      print(
        f"RESULT   command {lo:2d}-{hi:2d} deg off the heading: heading error "
        f"median {err2[b].median():.1f} deg, within 20 deg "
        f"{(err2[b] < 20).float().mean():.0%}, speed {(s2[b] / cmd_speed[b]).median():.2f}x"
      )
  d = later_dist[m & ~torch.isnan(later_dist)]
  if d.numel():
    print(
      f"RESULT 1.5 s after the touch the ball is {d.median():.2f} m from the "
      f"robot (median); within 1 m {(d < 1.0).float().mean():.0%}"
    )
  env.close()


if __name__ == "__main__":
  main()
