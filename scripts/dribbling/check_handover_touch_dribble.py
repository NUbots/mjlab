"""Hand-over: directional first touch, then the dribble.

The first-touch policy takes the pass; 0.4 s after the first touch control
switches to the dribble policy, commanded to keep the ball moving in the
direction the touch asked for (at 0.8 m/s). Reports falls, whether the ball
stays with the robot, and the ball's speed along the command over 6 s.

Run with:
  uv run python scripts/dribbling/check_handover_touch_dribble.py <touch.pt> <dribble.pt>
"""

import sys
from dataclasses import asdict

import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.dribbling.mdp import ReceiveCommand
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-FirstTouch-Flat-Booster-K1"
DRIBBLE_S = 6.0
DRIBBLE_SPEED = 0.8


def main() -> None:
  cfg = load_env_cfg(TASK, play=True)
  cfg.scene.num_envs = 1024
  cfg.curriculum = {}
  cfg.episode_length_s = 30.0
  agent_cfg = load_rl_cfg(TASK)
  base = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(base, clip_actions=agent_cfg.clip_actions)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  policies = []
  for ckpt in sys.argv[1:3]:
    runner = runner_cls(env, asdict(agent_cfg), device="cuda:0")
    runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
    policies.append(runner.get_inference_policy(device="cuda:0"))
  touch, dribble = policies
  rx = base.command_manager.get_term("ball_velocity")
  assert isinstance(rx, ReceiveCommand)
  robot, ball = base.scene["robot"], base.scene["ball"]
  n, dev = base.num_envs, base.device
  obs, _ = env.reset()
  direction = rx.command[:, :2] / rx.command[:, :2].norm(dim=-1, keepdim=True)
  alive = torch.ones(n, dtype=torch.bool, device=dev)
  switched = torch.zeros(n, dtype=torch.bool, device=dev)
  dribble_steps = torch.zeros(n, device=dev)
  kept = torch.ones(n, dtype=torch.bool, device=dev)
  along = torch.zeros(n, device=dev)
  limit = int(DRIBBLE_S / base.step_dt)
  with torch.no_grad():
    for _ in range(int(12.0 / base.step_dt)):
      switched |= rx.after_redirect
      act_touch, act_dribble = touch(obs), dribble(obs)
      rx.vel_command_w[:, :2] = torch.where(
        switched[:, None], DRIBBLE_SPEED * direction, rx.vel_command_w[:, :2]
      )
      action = torch.where(switched[:, None], act_dribble, act_touch)
      obs, _, dones, _ = env.step(action)
      alive &= ~dones.bool()
      live = switched & alive & (dribble_steps < limit)
      dribble_steps += live.float()
      rel = ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2]
      kept &= ~(live & (rel.norm(dim=-1) > 1.0))
      v = (ball.data.root_link_lin_vel_w[:, :2] * direction).sum(dim=-1)
      along += torch.where(live, v, torch.zeros_like(v))
  done = switched & (dribble_steps >= limit)
  tried = switched
  print(f"RESULT first touch -> dribble ({sys.argv[1]} -> {sys.argv[2]})")
  print(
    f"RESULT switched {tried.float().mean():.0%} of {n}; of those: fell "
    f"{(tried & ~alive).float().sum() / tried.float().sum():.0%}; ball kept within 1 m "
    f"for {DRIBBLE_S:.0f} s {(done & kept).float().sum() / tried.float().sum():.0%}; "
    f"ball speed along the command {(along[done & kept] / limit).mean():.2f} m/s "
    f"(commanded {DRIBBLE_SPEED})"
  )
  env.close()


if __name__ == "__main__":
  main()
